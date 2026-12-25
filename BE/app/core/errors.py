from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel


class NotFound(Exception):
    message = ""


class Conflict(Exception):
    code = ""
    message = ""


class ConflictResponse(BaseModel):
    code: str
    message: str


def handle_not_found(request: Request, exc: NotFound):
    return JSONResponse(status_code=404, content={"detail": exc.message})


def handle_conflict(request: Request, exc: Conflict):
    return JSONResponse(status_code=409, content={"code": exc.code, "message": exc.message})
