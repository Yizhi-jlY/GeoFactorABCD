# ABCD 本地科研检查面板
从项目根目录 `python REVIEW/_project_dashboard/start_dashboard.py`；打开 http://127.0.0.1:8765/，Ctrl+C 停止。只监听 localhost，不提供写接口；随刷新读取 REVIEW manifests、results run.json、D P0 原图/图层/叠图与指标。已验证 HTTP 200、图片、路径逃逸 403。不是公网发布。所有 P0 为软件诊断；真实 Qwen 模型未评估。
