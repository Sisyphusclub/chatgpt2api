# 生产环境优化详录（v1.7.0 → 当前整合版）

本文档记录了项目自 `v1.7.0` 基线以来，在实际生产高并发图像生成场景中逐步排查、压测并落地的核心优化，按演进维度与问题根因进行归纳。

---

## 一、从“多层叠加 Docker 补丁”到“单一整合源码仓库”

在生产运维阶段，为了实现小步灰度、快速回滚以及零中断排空部署，许多紧急修复与性能优化是通过 `FROM <上一版本镜像> + COPY <变更文件>` 的方式增量叠加构建的（最终生产运行镜像累计达到 116 层，包含 38 个有效祖先里程碑镜像）。

本仓库已将该生产运行镜像内的最终完整代码与前端源码提取、脱敏并重新整合为标准单仓库结构，统一由根目录的 [Dockerfile](../Dockerfile) 一次多阶段构建即可完整复现。

---

## 二、高并发入口、事件循环与 GIL 治理

### 1. ASGI 运行时升级与线程调度调优
- **问题现象**：持续高并发 multipart 图片上传时，请求进入业务处理前的解析阶段 P90 飙升至 `63s`、总耗时 P90 达 `133s`，即使已将日志与落盘异步化，仍出现入口事件循环饥饿。
- **优化措施**：
  - 安装并显式启用 `uvloop==0.23.0` 与 `httptools==0.9.0`（见 `Dockerfile` 启动参数 `--loop uvloop --http httptools`）。
  - 在 FastAPI `lifespan` 启动时设置 `sys.setswitchinterval(0.001)`（从默认 5ms 降至 1ms），显著减少计算型工作线程对 I/O 回调线程的 GIL 抢占延迟。
  - 将 AnyIO 默认线程池令牌数提升至 `2000`（`api_threadpool_tokens` 可配置）。
- **验证数据**：120 并发 × 2MiB multipart 上传 + CPU 竞争隔离压测中，P90 从 `asyncio/h11 @ 5ms` 的 **14.123s** 降至 `uvloop/httptools @ 1ms` 的 **2.276s**（提升 **6.2x**）。

### 2. 消除 `sanitize_output_text` 正则回溯导致的 GIL 假死
- **问题现象**：进程未重启也未 OOM，但 `/health` 健康检查超时超过 5s，上游网关报大量连接重置与 500。通过 `py-spy` 采样两次均定位到 GIL 被 `conversation.py` 的 `sanitize_output_text` 长期占满。
- **根因**：正则 `\s+([.,;:!?])` 在连续长空白字符后未紧跟标点时会逐后缀回溯，复杂度退化为 $O(n^2)$，且执行正则期间全程持有 Python GIL。
- **优化措施**：改为单次线性匹配连续空白并在回调中检查后继字符，保证 $O(n)$ 复杂度；100 万个连续空格输入处理耗时降至 ~2ms。

### 3. 诊断日志与调用日志全异步化
- **优化措施**：
  - `utils/log.py` 引入 `_AsyncStreamHandler(QueueHandler)`，队列上限 `8192`，后台守护线程消费写入 stderr；队列满时计数并异步告警，永不反向阻塞请求线程。
  - `services/log_service.py` 引入异步批量写入线程、倒序文件扫描分页读取以及非阻塞日志清理，并将调用日志记录移出主事件循环。

---

## 三、万级账号池调度与持久化优化

### 1. $O(1)$ / 线性游标身份索引调度
- **问题现象**：生产环境账号池规模达到 13,790 条凭证（13,061 个独立身份）时，每次选号都在持共享锁状态下全量重建身份分组并过滤全池，导致 `getting_account` 阶段 P90 高达 **54.56s**，记账阶段 P90 达 **29.78s**。
- **优化措施**（`services/account_service.py`）：
  - 维护按插入顺序的 `token <-> identity` 内存索引，账号增删改刷新时增量维护。
  - 选号从 round-robin 游标出发找到首个可用身份立即返回，不再扫描全池。
  - 同身份多凭证的配额同步与上传冷却同步均通过索引直接定位。
- **验证数据**：基于真实 13,790 账号快照的离线基准测试中，选号 P50 从 **28.097ms** 降至 **0.004ms**。

### 2. 选号锁超时边界与饱和保护
- **问题现象**：当具备图片上传配额的账号全部进入冷却或占满时，选号循环可能无视请求截止时间持续挂起。
- **优化措施**：将请求 `deadline` 透传至 `_acquire_next_candidate_token`，池饱和且到达截止时间时立即抛出 `no available image upload quota`，杜绝线程永久卡死。

### 3. P0 / P1 持久化与查询缓存优化
- **后台合并落盘**：高频账号状态/配额变更在持久化工作线程中自动合并为批量写入，关闭服务时执行同步最终刷盘，防止数据丢失。
- **紧凑 JSON 写入与轻量健康检查**（`services/storage/json_storage.py`）：`accounts.json` 采用紧凑格式写入降低磁盘 I/O；`health_check()` 改为仅读取 1 字节验证可读性，避免每 30 秒健康探针全量加载并反序列化 40MB+ 账号文件。
- **账号列表字节缓存**（`api/accounts.py` + `services/account_service.py`）：`/api/accounts` 返回预序列化并缓存的 JSON 字节流，在线程池中读取，仅在账号数据变更时失效重建。

---

## 四、图片生成状态机：时间预算、快速失败与精准重试

### 1. 全链路共享请求时间预算（`ImageResultBudget`）
- 流式生成、结果轮询与退避重试共享同一单调时钟截止时间（`image_result_timeout_secs`，默认 300s），避免多次重试叠加突破上游网关总超时。

### 2. 多种终态场景快速失败（Fast-Fail）
- **显式未调用生图工具**：上游返回 `tool_invoked=false`、非生图轮次且无图片结果 ID 时，立即终止轮询并明确返回原因或 502，不再盲等 300 秒轮询超时。
- **缺失原图 / 工具报错 / 非生图终态回复**：识别上游工具节点显式报错、省略工具节点及个人上下文纯文本回复等终态，快速收敛为明确的 400 或 502 错误并正确释放账号槽位，不误扣账号冷却。
- **合成画布（Synthetic Canvas）恢复保护**：仅在无参考图、完整纯分析流且无内容政策拒绝的严格前提下移除合成画布重试，防止歧义状态下误重试。
- **内容政策精准分类**：显式内容政策拒绝（包含官方证件防伪拒绝语句）直接映射为 HTTP 400 并保留原说明，不触发重试。

### 3. 上游抖动、503 限流与 Prepare 无 Conduit Token 重试
- **502/503/504 与并发限流退避**：覆盖 `/backend-api/f/conversation(/prepare)`、`/backend-api/files`、`chat_requirements`、`bootstrap` 等全路径；遇到 503 并发限流或 502/504 时按指数退避 + 随机抖动（尊重 `Retry-After`）重试，并仅释放槽位不标记账号失败。
- **Prepare 空 Conduit Token 重试**：当 `prepare` 未返回 `conduit token` 时先进行模型回退及可配置次数（`IMAGE_PREPARE_EMPTY_CONDUIT_RETRIES`，默认 4 次）的短抖动重试；若仍失败则标记该账号本请求未提交并切换账号重试，不扣账号健康分。
- **文件上传 429 冷却解析**（`utils/image_upload_limits.py`）：自动解析上游 429 响应中的 `Retry-After` 与中英文冷却提示（秒/分/时/天），为该账号施加精确上传冷却（60s ~ 48h）。

---

## 五、图片 I/O、校验与对象存储卸载

### 1. 本地 MinIO 对象存储与连接池复用
- 新增 `services/local_object_storage.py` 与 `services/r2_client.py`：
  - 启用 `CHATGPT2API_LOCAL_OBJECT_STORAGE=1` 后，生成的图片直接通过 S3 协议写入本地 MinIO 容器，不再重写每图 JSON 索引。
  - MinIO 客户端复用共享 `urllib3` Keep-Alive 连接池，配合桶生命周期规则自动清理过期图片，彻底将图片下载带宽与静态文件 I/O 移出 Python 业务进程。

### 2. 分组 R2 存储与出口灰度分流
- 新增 `services/r2_group_storage.py`：
  - 支持通过请求头 `X-Image-Storage-Group` 匹配环境变量 `CHATGPT2API_R2_TARGET_GROUP`，对指定分组将图片上传至 Cloudflare R2 并直接返回自定义 CDN 域名，上传失败自动回退本地存储。
  - 内置 Bresenham 平滑加权分流中间件（`CHATGPT2API_GROUP_DIRECT_PERCENT`），支持 0~100% 精准按比例在直连与代理池出口间灰度切流，并输出结构化阶段耗时日志。

### 3. 参考图输入预校验与上传/下载会话复用
- **入队前像素解码校验**（`api/image_inputs.py`）：`/v1/images/edits` 在分配账号前于受限线程池中对参考图和 Mask 执行像素级解码校验，坏图/非图片字节立即返回 HTTP `400 invalid_image`。
- **免像素重解码与会话复用**：对尺寸已在限制范围内的参考图跳过冗余完整像素加载；多图上传复用同一直连 Session，直连出口下图片下载直接复用主 Session，减少 TLS 握手开销。

---

## 六、自适应代理池、流量削减与协议完善

- **代理池健康惩罚与自动恢复**（`services/image_proxy_pool.py`）：失败出口按指数叠加惩罚与冷却（上限 300s），优先调度低惩罚健康出口；惩罚值随时间半衰（300s）并在请求成功后逐步衰减，故障恢复的出口可平滑重新承接流量。
- **Bootstrap 页面缓存**（`services/openai_backend_api.py`）：缓存上游引导页内容（TTL 120s），减少重复抓取与代理流量消耗。
- **模型与参数扩展**：
  - 新增 `gpt-image-2.6-flare` / `gpt-image-2.6-sunburst`。
  - 默认 `response_format=url`，透传 `background`、`output_format` 以及 GIF `frame_count` / `frame_duration_ms`。
  - `/images/{image_path:path}` 同时注册 `GET` 与 `HEAD` 并返回正确 CORS 头。
  - 修复 `services/oauth_login_service.py` 移除过时的 `max_age=0` OAuth 参数。
