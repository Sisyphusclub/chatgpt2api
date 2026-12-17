# ChatGPT2API (High-Concurrency Production Edition)

基于 ChatGPT2API v1.7.0 基线进行深度高并发、低延迟与稳定性重构的生产版本。支持 OpenAI 兼容协议（Chat Completions、Responses、Images Generations/Edits、Anthropic Messages），内置 Next.js 管理后台、多后端持久化（JSON / SQLite / PostgreSQL / Git）、自适应代理池与 S3/MinIO/R2 图片对象存储卸载。

> 本仓库已将线上长期迭代叠加的多层 Docker 热修补丁整合为**单一可独立构建的干净源码树**与多阶段 `Dockerfile`，移除了全部敏感配置、账号数据与私有域名。完整技术细节与压测数据见 [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)。

---

## 核心优化总览

围绕**万级账号池**、**高并发图生图/文生图**与**上游不稳定场景**，本项目累计完成了 7 大类、30+ 项生产级优化：

### 1. 高并发入口与事件循环优化
- **ASGI 栈升级**：切换为 `uvloop 0.23.0` + `httptools 0.9.0`，同时在应用启动时将 `sys.setswitchinterval(0.001)` 从默认 5ms 降至 1ms，避免 CPU 密集型图片处理饿死 Socket I/O 与健康检查。
- **线程池与有界并发**：将 AnyIO 默认线程池上限提升至可配置 `2000`；图片校验、URL 拉取与处理器并发均独立设限，防止线程风暴打满宿主资源。
- **异步无阻塞日志**：诊断日志改用 `QueueHandler(maxsize=8192)` + 后台消费线程，stderr 慢写永不阻塞业务请求；调用日志改为后台批量刷盘、倒序分页读取与非阻塞清理。
- **消除正则 ReDoS / GIL 假死**：重写 `sanitize_output_text` 中的空白字符清理逻辑，消除 `\s+([.,;:!?])` 的二次方回溯，避免异常上游响应长时持有 GIL 导致 `/health` 超时和 500。

### 2. 万级账号池调度与持久化优化
- **身份索引取代全表扫描**：在 `AccountService` 中维护按插入顺序的 `token <-> identity` 索引，选号从游标出发命中即停，配额同步与上传冷却均走索引更新。隔离基准（13,790 凭证）选号 P50 从 **28.097ms 降至 0.004ms**。
- **锁竞争与超时死等修复**：修复上传额度打满时账号选号无视截止时间挂起的问题，严格遵守请求时间预算（deadline）。
- **合并持久化与轻量健康检查**：账号状态更新在后台持久化线程中合并批量写入并采用紧凑 JSON 序列化；`/health` 不再全量读取解码 40MB+ `accounts.json`，仅做轻量可读探测；`/api/accounts` 增加 JSON 字节级缓存与写入自动失效。

### 3. 全链路时间预算、快速失败（Fast-Fail）与精准重试
- **统一请求时间预算 (`ImageResultBudget`)**：流式等待、轮询与退避共享同一截止时间，重试不会重置总超时。
- **终态快速失败**：
  - 上游显式返回未触发图片工具（`tool_invoked=false`）、工具节点显式报错、缺失编辑原图提示、非生图终态文本回复时立即退出轮询，避免白等 300 秒超时。
  - 内容政策拒绝（含官方证件伪造等拒绝语句）精准分类为 HTTP `400` 且不浪费重试。
- **细粒度故障隔离与重试**：
  - `prepare` 阶段未返回 `conduit token` 自动短退避重试并可换号，不误伤账号健康分。
  - 上游 `502/503/504` 与 `503 concurrency limit` 统一指数退避 + 随机抖动重试并释放槽位。
  - 参考图上传遇 `429` 自动解析中英文重置倒计时并施加精确账号冷却（`utils/image_upload_limits.py`）。

### 4. 图片 I/O、校验与对象存储卸载
- **本地 MinIO / S3 对象存储**：支持开启 `CHATGPT2API_LOCAL_OBJECT_STORAGE=1`，图片直接写入本地 MinIO（复用 `urllib3` Keep-Alive 连接池），由反向代理/CDN 直接对外提供图片下载，彻底解放 Python 业务进程。
- **分组 R2 直连与灰度分流**：支持通过环境变量 `CHATGPT2API_R2_TARGET_GROUP` 按分组写入 Cloudflare R2 并支持直连/代理出口按百分比灰度分流（Bresenham 平滑分配）。
- **入队前像素级预校验与免解码优化**：`/v1/images/edits` 在选号前即异步校验参考图与 Mask 的完整像素流，损坏文件直接 `400 invalid_image`；尺寸合规的上传图片跳过冗余像素加载，直连模式下复用上传/下载 HTTP 会话。

### 5. 自适应代理池与流量削减
- **自适应健康惩罚 (`ImageProxyPool`)**：出口故障按指数升级惩罚与冷却（上限 300s），成功请求逐步衰减惩罚自动恢复；支持按请求预算截止时间等待。
- **Bootstrap 页面缓存**：对上游页面引导请求增加带 TTL 的共享缓存，显著降低重复握手与代理出口流量消耗。

### 6. 模型与协议增强
- 新增支持 `gpt-image-2.6-flare`、`gpt-image-2.6-sunburst`。
- 生图/改图接口默认 `response_format=url`，支持 `background`、`output_format`（含 `gif` 的 `frame_count` / `frame_duration_ms` 参数校验与透传）。
- `/images/{image_path:path}` 原生支持 `GET` 与 `HEAD`（含 CORS `HEAD` 头）。
- 修复 OAuth 登录移除 `max_age=0` 参数导致的登录异常。

### 7. 容器资源护栏与平滑停机
- `docker-compose.yml` 内置 `mem_limit` / `memswap_limit`、`oom_score_adj: 500`、`pids_limit: 8192`、`ulimits.nofile: 1048576`、`net.core.somaxconn: 65535` 及 `stop_grace_period: 360s`，确保在途长耗时生图任务平滑排空，同时防止单容器 OOM 拖垮宿主机。

---

## 快速开始

### 1. 准备配置文件

```bash
cp .env.example .env
cp config.example.json config.json
```

编辑 `.env`，至少修改 `CHATGPT2API_AUTH_KEY` 为强随机密钥。

### 2. 使用 Docker Compose 构建并启动

```bash
docker compose up -d --build
```

服务默认监听 `127.0.0.1:8000`（可在 `.env` 中通过 `CHATGPT2API_BIND_ADDRESS` 与 `CHATGPT2API_PORT` 调整）。

### 3. （可选）启用本地 MinIO 对象存储

如需将生成图片托管至本地 MinIO 对象存储并通过反向代理/CDN 对外提供访问：

```bash
# 1. 启动 MinIO 对象存储
docker compose -f object-store.compose.yml up -d

# 2. 在 MinIO 中创建 bucket 与只写凭据，并在 .env 中配置：
#    CHATGPT2API_LOCAL_OBJECT_STORAGE=1
#    LOCAL_IMAGE_S3_ENDPOINT=http://object-store:9000
#    LOCAL_IMAGE_S3_ACCESS_KEY=...
#    LOCAL_IMAGE_S3_SECRET_KEY=...
#    LOCAL_IMAGE_S3_BUCKET=chatgpt2api-objects
#    LOCAL_IMAGE_PUBLIC_BASE_URL=https://your-cdn.example.com/chatgpt2api-objects
```

---

## 目录结构

```text
.
├── api/                     # FastAPI 路由、中间件、图片输入校验与管理接口
├── services/                # 核心业务：账号调度、代理池、上游协议、对象存储、日志与备份
│   ├── protocol/            # OpenAI / Anthropic 协议适配与会话/生图流式状态机
│   ├── register/            # 账号注册辅助模块
│   └── storage/             # JSON / SQLite / PostgreSQL / Git 存储后端
├── utils/                   # 日志异步队列、图片上传限流解析、Sentinel/PoW 工具
├── web/                     # Next.js 16 管理前端源码
├── scripts/                 # 运维与迁移脚本
├── tests/                   # 离线单元测试与回归验证用例
├── docs/OPTIMIZATIONS.md    # 详细优化架构说明与演进记录
├── Dockerfile               # 整合后的多阶段单次构建 Dockerfile
├── docker-compose.yml       # 生产调优 Docker Compose 配置
└── object-store.compose.yml # 可选本地 MinIO 对象存储 Compose 配置
```

---

## 运行离线测试

```bash
uv run python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 许可证

本项目延续原项目 [MIT License](LICENSE)。
