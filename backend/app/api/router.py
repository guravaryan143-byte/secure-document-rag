from fastapi import APIRouter

from . import auth, documents, health, query

api_router = APIRouter()
for module in (health, auth, documents, query):
    api_router.include_router(module.router)
