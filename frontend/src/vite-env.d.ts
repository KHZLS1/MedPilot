/// <reference types="vite/client" />

/**
 * 前端环境变量的类型声明。
 *
 * ⚠️ 必须放在 `src/` 下：tsconfig 的 `include` 是 `["src"]`，根目录那份
 * `vite-env.d.ts` 其实**不参与类型检查**（留着是 vite 模板的惯例）。
 * 所以 `import.meta.env` 的补充声明要写在能被 include 到的地方。
 */
interface ImportMetaEnv {
  /**
   * 无人值守大屏用的静态管理令牌（对应后端 `AUTH_ADMIN_TOKEN`）。
   *
   * 只给「开机就要显示大屏、不方便走登录页」的展厅设备用。构建时内联进
   * bundle ⇒ 拿到前端产物的人就能读到它，**不要**在多人共用的环境里配。
   * 留空则大屏退回「必须用 admin 账号登录」。
   */
  readonly VITE_ADMIN_TOKEN?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
