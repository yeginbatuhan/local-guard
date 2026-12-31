import os

import uvicorn

uvicorn.run("local_guard.api:app", host="127.0.0.1", port=int(os.environ.get("LOCAL_GUARD_PORT", "8110")))
