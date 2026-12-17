# Changelog

## v1.7.0-production - 2026-12-09

+ [修复] 图片生成准备阶段（prepare）未返回 conduit token 时自动退避重试并在必要时切换账号，避免误判账号失败或浪费额度
+ [修复] 上游 502/503/504 与并发限流（503 concurrency limit）统一指数退避 + 抖动重试，释放槽位不扣账号健康分
+ [修复] OAuth 登录参数移除过时的 `max_age=0`，修复登录流程异常
+ [优化] 识别上游显式工具错误、省略工具节点及非生图终态回复，实现快速失败（Fast-Fail），不再盲等 300 秒轮询超时
+ [优化] P0/P1 性能与 I/O 全面优化：accounts.json 紧凑持久化与轻量健康检查、本地对象存储复用 urllib3 Keep-Alive 连接池、日志异步批量刷盘与倒序读取、`/api/accounts` JSON 字节缓存、参考图免像素解码校验、直连会话复用
+ [修复] 修复高并发下参考图上传额度耗尽时的账号选择锁竞争与死等超时问题
+ [优化] 图片协议与错误分类增强：统一 prepare/提交根消息 ID、缺失原图场景快速识别、显式内容政策拒绝精准映射 400 且不重试
+ [修复] 修复 `sanitize_output_text` 中 `\s+([.,;:!?])` 正则回溯引发的 O(n²) GIL 阻塞与服务假死（500）
+ [新增] 支持本地 S3/MinIO 对象存储与按分组的 Cloudflare R2 直连存储，彻底将图片下载流量从 Python 业务进程卸载
+ [优化] 万级账号池 O(1)/线性调度索引：取消持锁全量扫描与身份分组重建，单次选号中位耗时从 ~28ms 降至 ~0.004ms
+ [优化] 入口高并发架构升级：切换 `uvloop` + `httptools`、将 Python 线程切换间隔调整为 1ms、异步有界诊断日志队列、账号状态合并落盘
+ [新增] 支持 `gpt-image-2.6-flare` / `gpt-image-2.6-sunburst` 模型、`background` / `output_format` / GIF 帧参数透传、默认 `response_format=url` 及 `/images/*` 原生 `HEAD` 请求支持
+ [新增] 参考图与 Mask 在入队前进行像素级解码预校验，非法/损坏图片直接返回 400 `invalid_image`
+ [优化] 代理池自适应健康惩罚与指数衰减恢复、文件上传 429 冷却解析、Bootstrap 页面缓存、全链路统一请求时间预算（Result Budget）

## v1.7.0 - 2026-10-03

+ [基础] ChatGPT2API v1.7.0 基线版本（兼容 OpenAI Chat / Responses / Images / Anthropic Messages 协议与 Next.js 管理后台）
