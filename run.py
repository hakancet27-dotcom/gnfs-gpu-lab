"""Launch GNFS GPU Sieving & Optimization Laboratory on 127.0.0.1:8795."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.server:app", host="127.0.0.1", port=8795, log_level="info", reload=True)
