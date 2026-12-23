"""对话多模态能力路由：医疗报告解析、扫描 PDF 视觉 OCR、长报告分块召回与语音转文字（ASR）。

接口（全部挂在 `Depends(get_current_user)` 下）：
  - POST /api/chat/attachments  上传医疗报告（PDF/DOCX/TXT/MD/CSV）或医疗图片（JPG/PNG/WebP/BMP），
                                自动支持扫描型 PDF 转图识字，并顺带抽取结构化体检/化验指标。
  - POST /api/chat/transcribe   将前端录制的语音（WAV/WebM/MP3/M4A/OGG）转写为中文文本；
                                优先调用支持 ASR 的已配置厂商（含跨厂商自动复用）。
"""
from __future__ import annotations

import asyncio
import base64
import io
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from openai import OpenAI
from PIL import Image, ImageOps

from ..ai_config import (
    get_llm_providers_public,
    resolve_asr_config,
    resolve_vision_config,
    use_user_llm_context,
)
from ..auth import get_current_user
from ..lab_trends import extract_lab_metrics
from ..models import User
from ..rate_limit import enforce_llm_rate_limit

router = APIRouter(prefix="/api/chat", tags=["多模态与附件"])

ALLOWED_DOC_EXTS = {".pdf", ".docx", ".txt", ".md", ".csv"}
ALLOWED_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_AUDIO_EXTS = {".wav", ".webm", ".mp3", ".m4a", ".ogg", ".flac"}

MAX_DOC_BYTES = 20 * 1024 * 1024     # 20 MB（支持数十页完整年度体检报告）
MAX_IMG_BYTES = 10 * 1024 * 1024     # 10 MB
MAX_AUDIO_BYTES = 15 * 1024 * 1024   # 15 MB
MAX_EXTRACTED_CHARS = 40000          # 完整保留长报告正文，问诊时按相关性+异常项智能分块召回
MAX_PDF_PAGES = 50
MAX_SCAN_PDF_PAGES = 4               # 扫描件 PDF 自动转图 OCR 的最大页数
MAX_IMAGE_EDGE = 1600
THUMB_EDGE = 180

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_ABNORMAL_HINTS = (
    "偏高", "偏低", "升高", "降低", "下降", "阳性", "异常", "↑", "↓",
    "结论", "综述", "建议", "诊断", "复查", "提示", "结节", "囊肿",
    "脂肪肝", "增厚", "钙化", "危急", "高于", "低于", "超标", "阳性(+)",
)

VISION_MEDICAL_PROMPT = (
    "你是一名专业的医学影像与检验单信息提取助手。请仔细查看用户上传的医疗相关图片"
    "（可能是化验单、体检报告、检查结论、药品包装/说明书或皮肤/患处照片），"
    "按以下要求忠实提取内容：\n"
    "1. 如果是检验单、体检报告、病历或处方照片：逐项准确转录检查项目名称、实测数值、单位、参考范围以及偏高/偏低/阳性等异常标记（不要遗漏异常项）；\n"
    "2. 如果是药品包装或说明书：提取药品通用名/商品名、主要成分、规格与适应症/注意事项；\n"
    "3. 如果是皮肤、口腔、舌象或外伤照片：客观描述可见部位、颜色、形态、边界与范围，不要下确定性诊断；\n"
    "4. 仅陈述图片中清晰可见的内容，看不清的字段明确注明「字迹模糊」，严禁编造数据。\n"
    "请使用简洁清晰的中文条目输出。"
)


async def _read_bounded(file: UploadFile, max_bytes: int, label: str = "文件") -> bytes:
    """分块读取上传文件并硬限体积，防止超大文件打爆内存。"""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            mb = max_bytes // (1024 * 1024)
            raise HTTPException(status_code=413, detail=f"{label}过大，单个不能超过 {mb} MB")
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_text_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_docx_xml_fallback(data: bytes) -> str:
    """纯标准库 DOCX 文本兜底解析（兼容表格与段落）。"""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    lines: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p"):
            texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
            line = "".join(texts).strip()
            if line:
                lines.append(line)
    return "\n".join(lines)


def render_pdf_pages_as_images(data: bytes, max_pages: int = MAX_SCAN_PDF_PAGES) -> tuple[list[bytes], int]:
    """用 PyMuPDF 将扫描版 PDF 渲染为 JPEG 字节列表，返回 `(images, total_pages)`。"""
    try:
        import pymupdf
    except ImportError as e:
        raise ValueError(
            "该 PDF 为扫描件且服务端未安装 PyMuPDF，请截图后作为图片上传以启用视觉识别。"
        ) from e

    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        total_pages = len(doc)
        pages: list[bytes] = []
        mat = pymupdf.Matrix(2.0, 2.0)  # ~144 DPI，清晰度足够读取小号化验单数字
        for idx in range(min(total_pages, max_pages)):
            pix = doc[idx].get_pixmap(matrix=mat, alpha=False)
            pages.append(pix.tobytes("jpeg"))
        return pages, total_pages
    finally:
        doc.close()


def _ocr_scanned_pdf(data: bytes, filename: str) -> tuple[str, dict]:
    """扫描型 PDF 自动转图并逐页走视觉大模型提取内容。"""
    page_images, total_pages = render_pdf_pages_as_images(data, max_pages=MAX_SCAN_PDF_PAGES)
    if not page_images:
        raise ValueError("该 PDF 无可渲染页面")

    parts: list[str] = []
    used_model = ""
    first_thumb: str | None = None
    for idx, img_bytes in enumerate(page_images, start=1):
        vlm_url, thumb_url, _, _ = prepare_image_for_vision(img_bytes)
        if first_thumb is None:
            first_thumb = thumb_url
        page_text, model_name = analyze_medical_image(vlm_url, f"{filename}#p{idx}")
        used_model = model_name
        if page_text.strip():
            parts.append(f"[第 {idx} 页 · 扫描件视觉识别]\n{page_text.strip()}")

    combined = "\n\n".join(parts).strip()
    if not combined:
        raise ValueError("扫描版 PDF 视觉识别未提取到有效文字，请确认画面清晰")
    if total_pages > MAX_SCAN_PDF_PAGES:
        combined += f"\n\n（注：该扫描 PDF 共 {total_pages} 页，已自动识图前 {MAX_SCAN_PDF_PAGES} 页）"

    return combined, {
        "pages": total_pages,
        "ocr_used": True,
        "model": used_model,
        "preview_url": first_thumb,
        "truncated": total_pages > MAX_SCAN_PDF_PAGES,
    }


def extract_text_from_document(
    filename: str,
    data: bytes,
    *,
    allow_pdf_ocr: bool = True,
) -> tuple[str, dict]:
    """从 PDF / DOCX / TXT / MD / CSV 字节流中提取医疗报告纯文本。

    当 PDF 无文字层（医院导出的纯扫描件）且 `allow_pdf_ocr=True` 时，
    自动用 PyMuPDF 渲染页面并调用视觉大模型完成 OCR 提取。
    """
    ext = Path(filename).suffix.lower()
    meta: dict = {"ocr_used": False}

    if ext in {".txt", ".md", ".csv"}:
        text = _decode_text_bytes(data)
    elif ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError("服务端未安装 PDF 解析依赖（pypdf）") from e
        reader = PdfReader(io.BytesIO(data))
        total_pages = len(reader.pages)
        meta["pages"] = total_pages
        parts: list[str] = []
        for idx, page in enumerate(reader.pages[:MAX_PDF_PAGES], start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                parts.append(f"[第 {idx} 页]\n{page_text}")
        text = "\n\n".join(parts).strip()
        # 扫描型 PDF：文字层极少时自动转图走视觉识别
        if len(re.sub(r"\s+", "", text)) < 25:
            if allow_pdf_ocr:
                return _ocr_scanned_pdf(data, filename)
            raise ValueError(
                "该 PDF 未提取到可选文字（可能是纯扫描件/图片型 PDF），请截图后作为图片上传以启用视觉识别。"
            )
    elif ext == ".docx":
        text = ""
        try:
            import docx2txt
            text = (docx2txt.process(io.BytesIO(data)) or "").strip()
        except Exception:
            text = ""
        if not text:
            try:
                text = _extract_docx_xml_fallback(data)
            except Exception as e:
                raise ValueError("无法解析该 Word 文档，请确认文件为有效的 .docx 格式") from e
    else:
        raise ValueError(f"暂不支持的文件类型：{ext or '未知'}")

    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        raise ValueError("文档内容为空，未提取到有效文字")

    truncated = len(text) > MAX_EXTRACTED_CHARS
    if truncated:
        text = text[:MAX_EXTRACTED_CHARS].rstrip() + f"\n…（内容过长，已保留前 {MAX_EXTRACTED_CHARS} 字）"
    meta["truncated"] = truncated
    return text, meta


def select_relevant_attachment_chunks(
    text: str,
    question: str,
    *,
    max_chars: int = 7200,
    chunk_size: int = 900,
    overlap: int = 120,
) -> str:
    """长医疗报告智能分块召回：优先保留异常指标段落 + 与当前提问最相关的段落。

    短报告（<= max_chars）原样返回；数十页的年度体检报告不再简单截断前 6000 字，
    避免位于末尾的异常检查结论被丢弃。
    """
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean

    # 1. 按自然段落/页边界合并切块
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", clean) if b.strip()]
    chunks: list[str] = []
    buf = ""
    for blk in raw_blocks:
        if len(blk) > chunk_size:
            if buf:
                chunks.append(buf)
                buf = ""
            step = max(200, chunk_size - overlap)
            for start in range(0, len(blk), step):
                piece = blk[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
        elif not buf:
            buf = blk
        elif len(buf) + 2 + len(blk) <= chunk_size:
            buf = f"{buf}\n\n{blk}"
        else:
            chunks.append(buf)
            buf = blk
    if buf:
        chunks.append(buf)

    if len(chunks) <= 1:
        return clean[:max_chars]

    # 2. 提取提问关键词（2字以上中文词片段 + 英文/数字缩写）
    q_clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", " ", question or "").strip()
    q_tokens: set[str] = set()
    for tok in q_clean.split():
        if re.fullmatch(r"[A-Za-z0-9]+", tok) and len(tok) >= 2:
            q_tokens.add(tok.lower())
        elif len(tok) >= 2:
            for i in range(len(tok) - 1):
                q_tokens.add(tok[i : i + 2])

    # 3. 给每块打分：首块（基本结论/基本信息）+ 异常项密度 + 提问相关性
    scored: list[tuple[float, int]] = []
    for idx, ch in enumerate(chunks):
        low = ch.lower()
        abn_hits = sum(1 for h in _ABNORMAL_HINTS if h in ch)
        q_hits = sum(1 for t in q_tokens if t in low)
        head_bonus = 2.5 if idx == 0 else (1.5 if idx == len(chunks) - 1 else 0.0)
        score = head_bonus + min(abn_hits, 8) * 1.6 + min(q_hits, 12) * 1.2
        scored.append((score, idx))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_indices: list[int] = []
    used_chars = 0
    for _, idx in scored:
        ch_len = len(chunks[idx]) + 24
        if used_chars + ch_len > max_chars and chosen_indices:
            continue
        chosen_indices.append(idx)
        used_chars += ch_len
        if used_chars >= max_chars - 200:
            break

    chosen_indices.sort()
    header = (
        f"（注：原文共 {len(clean)} 字 / {len(chunks)} 段，"
        f"已按异常指标与提问相关性智能召回最关键的 {len(chosen_indices)} 段）"
    )
    body = "\n\n---\n\n".join(chunks[i] for i in chosen_indices)
    return f"{header}\n\n{body}"[: max_chars + 160]


def prepare_image_for_vision(data: bytes) -> tuple[str, str, int, int]:
    """校验并按比例缩放图片，返回 `(vlm_data_url, thumb_data_url, orig_w, orig_h)`。"""
    try:
        with Image.open(io.BytesIO(data)) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            orig_w, orig_h = img.size
            if img.mode not in ("RGB", "L"):
                # 透明 PNG 铺白底，避免医学报告黑字在透明底变黑
                bg = Image.new("RGB", img.size, (255, 255, 255))
                if img.mode == "RGBA":
                    bg.paste(img, mask=img.split()[-1])
                else:
                    bg.paste(img.convert("RGB"))
                img = bg
            elif img.mode == "L":
                img = img.convert("RGB")

            vlm_img = img.copy()
            vlm_img.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
            vlm_buf = io.BytesIO()
            vlm_img.save(vlm_buf, format="JPEG", quality=88, optimize=True)
            vlm_b64 = base64.b64encode(vlm_buf.getvalue()).decode("ascii")
            vlm_url = f"data:image/jpeg;base64,{vlm_b64}"

            thumb_img = img.copy()
            thumb_img.thumbnail((THUMB_EDGE, THUMB_EDGE), Image.Resampling.LANCZOS)
            thumb_buf = io.BytesIO()
            thumb_img.save(thumb_buf, format="JPEG", quality=76, optimize=True)
            thumb_b64 = base64.b64encode(thumb_buf.getvalue()).decode("ascii")
            thumb_url = f"data:image/jpeg;base64,{thumb_b64}"
            return vlm_url, thumb_url, orig_w, orig_h
    except Exception as e:
        raise ValueError("无法识别该图片文件，请上传清晰有效的 JPG / PNG / WebP 图片") from e


def analyze_medical_image(vlm_data_url: str, filename: str) -> tuple[str, str]:
    """调用当前生效或跨厂商复用的多模态视觉大模型提取医疗图片/检验单内容。"""
    base_url, vision_model, api_key = resolve_vision_config()
    if not (base_url and vision_model and api_key):
        info = get_llm_providers_public().get("active") or {}
        pname = info.get("provider_name") or "当前厂商"
        raise ValueError(
            f"{pname} 暂未配置视觉识别模型。请打开左侧「模型配置」，"
            "切换或绑定支持图片识别的厂商（如硅基流动 / 通义千问 / 智谱 / OpenAI）或在厂商表单中填写视觉识别模型。"
        )

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=45.0, max_retries=0)
    resp = client.chat.completions.create(
        model=vision_model,
        temperature=0.1,
        max_tokens=1600,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_MEDICAL_PROMPT},
                    {"type": "image_url", "image_url": {"url": vlm_data_url}},
                ],
            }
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError(f"视觉模型（{vision_model}）未返回识别结果")
    if len(text) > MAX_EXTRACTED_CHARS:
        text = text[:MAX_EXTRACTED_CHARS].rstrip() + "\n…（已截断）"
    return text, vision_model


def clean_asr_transcript(raw_text: str) -> str:
    """清理 SenseVoice 等模型输出的控制标签（如 <|zh|><|NEUTRAL|><|Speech|>）。"""
    cleaned = _SENSEVOICE_TAG_RE.sub("", raw_text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _transcribe_audio_sync(filename: str, data: bytes, content_type: str) -> tuple[str, str]:
    base_url, asr_model, api_key = resolve_asr_config()
    if not (base_url and asr_model and api_key):
        raise ValueError("当前未配置支持服务端语音识别的模型厂商，请使用浏览器自带语音输入")

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=30.0, max_retries=0)
    resp = client.audio.transcriptions.create(
        model=asr_model,
        file=(filename, data, content_type or "audio/wav"),
    )
    raw = getattr(resp, "text", None)
    if raw is None and isinstance(resp, dict):
        raw = resp.get("text", "")
    return clean_asr_transcript(str(raw or "")), asr_model


@router.post("/attachments", summary="上传并解析医疗报告或检查图片（含扫描 PDF 自动识图与指标抽取）")
async def parse_chat_attachment(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    _rl: None = Depends(enforce_llm_rate_limit),
):
    started = time.perf_counter()
    raw_name = Path(file.filename or "attachment").name
    ext = Path(raw_name).suffix.lower()

    with use_user_llm_context(user.id):
        if ext in ALLOWED_DOC_EXTS:
            data = await _read_bounded(file, MAX_DOC_BYTES, label="医疗报告")
            if not data:
                raise HTTPException(status_code=400, detail="上传文件为空")
            try:
                text, meta = await asyncio.to_thread(extract_text_from_document, raw_name, data)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            except Exception as e:
                print(f"[multimodal][错误] 解析报告失败 ({raw_name}): {type(e).__name__}: {e}")
                raise HTTPException(status_code=500, detail="报告解析失败，请检查文件是否损坏") from e

            detected = extract_lab_metrics(text)
            return {
                "kind": "document",
                "filename": raw_name,
                "size_bytes": len(data),
                "extracted_text": text,
                "char_count": len(text),
                "truncated": bool(meta.get("truncated")),
                "pages": meta.get("pages"),
                "ocr_used": bool(meta.get("ocr_used")),
                "preview_url": meta.get("preview_url"),
                "model": meta.get("model"),
                "detected_metrics": detected,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
            }

        if ext in ALLOWED_IMG_EXTS:
            data = await _read_bounded(file, MAX_IMG_BYTES, label="图片")
            if not data:
                raise HTTPException(status_code=400, detail="上传图片为空")
            try:
                vlm_url, thumb_url, orig_w, orig_h = await asyncio.to_thread(prepare_image_for_vision, data)
                text, vision_model = await asyncio.to_thread(analyze_medical_image, vlm_url, raw_name)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            except Exception as e:
                print(f"[multimodal][错误] 图片视觉识别失败 ({raw_name}): {type(e).__name__}: {e}")
                raise HTTPException(
                    status_code=502,
                    detail="图片识别调用失败，请检查当前模型厂商的视觉模型配置或网络状态",
                ) from e

            detected = extract_lab_metrics(text)
            return {
                "kind": "image",
                "filename": raw_name,
                "size_bytes": len(data),
                "width": orig_w,
                "height": orig_h,
                "extracted_text": text,
                "char_count": len(text),
                "truncated": False,
                "pages": None,
                "ocr_used": True,
                "preview_url": thumb_url,
                "model": vision_model,
                "detected_metrics": detected,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
            }

    supported = "PDF（含扫描件）、DOCX、TXT、CSV、JPG、PNG、WebP"
    raise HTTPException(status_code=400, detail=f"不支持的文件格式「{ext or '无后缀'}」，目前支持：{supported}")


@router.post("/transcribe", summary="语音转文字（医疗问诊语音输入）")
async def transcribe_voice(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    _rl: None = Depends(enforce_llm_rate_limit),
):
    started = time.perf_counter()
    raw_name = Path(file.filename or "voice.wav").name
    ext = Path(raw_name).suffix.lower() or ".wav"
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"不支持的音频格式：{ext}")

    data = await _read_bounded(file, MAX_AUDIO_BYTES, label="音频文件")
    if len(data) < 64:
        raise HTTPException(status_code=400, detail="录音时间过短，请重试")

    try:
        with use_user_llm_context(user.id):
            text, asr_model = await asyncio.to_thread(
                _transcribe_audio_sync, raw_name, data, file.content_type or "audio/wav"
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        print(f"[multimodal][错误] 语音转写失败: {type(e).__name__}: {e}")
        raise HTTPException(status_code=502, detail="语音转写服务暂时不可用，请稍后重试") from e

    return {
        "text": text,
        "model": asr_model,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }
