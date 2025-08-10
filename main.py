import os
import io
import base64
import logging
import requests
import asyncio
from contextlib import asynccontextmanager
from http import HTTPStatus
from fastapi import FastAPI, Request, Response
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

TOKEN = os.getenv("TELEGRAM_TOKEN")
HF_TOKEN = os.getenv("HF_TOKEN")
WEBHOOK_BASE = os.getenv("WEBHOOK_URL")  # e.g. https://your-service.up.railway.app
HF_MODEL_URL = os.getenv("HF_MODEL_URL", "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2")

if not TOKEN or not HF_TOKEN:
    log.error("Environment variables TELEGRAM_TOKEN and HF_TOKEN must be set.")
    raise SystemExit("Missing TELEGRAM_TOKEN or HF_TOKEN")

# Initialize telegram application but DON'T use getUpdates (updater=None)
app_ptb = (
    Application.builder()
    .token(TOKEN)
    .updater(None)   # important for webhook mode
    .build()
)

# ---- Handlers ----
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("سلام! متن بده تا برات عکس بسازم 🎨")

async def generate_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    prompt = update.message.text.strip()
    if not prompt:
        await update.message.reply_text("لطفاً یک متن برای تولید تصویر وارد کن.")
        return

    await update.message.reply_text("⏳ در حال ساخت تصویر... لطفاً کمی صبر کن.")
    # run blocking requests in threadpool to avoid blocking event loop
    def call_hf(p):
        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        try:
            resp = requests.post(HF_MODEL_URL, headers=headers, json={"inputs": p}, timeout=120)
            return resp
        except Exception as e:
            return e

    resp = await asyncio.to_thread(call_hf, prompt)

    if isinstance(resp, Exception):
        log.exception("HF request failed")
        await update.message.reply_text("❌ خطا در ارتباط با سرویس ساخت تصویر.")
        return

    if resp.status_code == 200:
        ctype = resp.headers.get("content-type","")
        # case A: binary image returned (image/png, image/jpeg) — common for many HF image models
        if ctype.startswith("image/"):
            img_bytes = resp.content
            bio = io.BytesIO(img_bytes)
            bio.name = "image.png"
            bio.seek(0)
            await update.message.reply_photo(photo=bio, caption=f"✅ تصویر ساخته شد برای: {prompt}")
            return

        # case B: JSON response (maybe base64 inside)
        try:
            j = resp.json()
            # look for long base64-like strings in json values
            found_b64 = None
            def search(obj):
                nonlocal found_b64
                if found_b64:
                    return
                if isinstance(obj, dict):
                    for v in obj.values():
                        search(v)
                elif isinstance(obj, list):
                    for it in obj:
                        search(it)
                elif isinstance(obj, str) and len(obj) > 200:
                    # heuristic: typical base64 png starts with iVBOR... or /9j/...
                    if obj.startswith("iVBOR") or obj.startswith("/9j/") or obj.startswith("data:image"):
                        found_b64 = obj
            search(j)
            if found_b64:
                # strip data:image/...;base64, if present
                if found_b64.startswith("data:"):
                    found_b64 = found_b64.split("base64,")[-1]
                img = base64.b64decode(found_b64)
                bio = io.BytesIO(img); bio.name="image.png"; bio.seek(0)
                await update.message.reply_photo(photo=bio, caption=f"✅ تصویر ساخته شد برای: {prompt}")
                return
        except Exception:
            pass

        # unknown format
        log.error("Unknown HF response format: headers=%s body=%s", resp.headers, resp.text[:400])
        await update.message.reply_text("❌ پاسخ از سرویس تصویر نامشخص بود. لاگ‌ها رو چک کن.")
    else:
        log.error("HF error %s: %s", resp.status_code, resp.text[:400])
        await update.message.reply_text(f"❌ خطا در ساخت تصویر: {resp.status_code}. ممکنه سرویس شلوغ باشه یا توکن HF مشکل داشته باشه.")

# add handlers
app_ptb.add_handler(CommandHandler("start", start))
app_ptb.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, generate_image))

# ---- FastAPI app + lifespan to set webhook ----
@asynccontextmanager
async def lifespan(_: FastAPI):
    if not WEBHOOK_BASE:
        log.error("WEBHOOK_URL env not set; webhook cannot be configured automatically.")
    else:
        webhook_url = f"{WEBHOOK_BASE.rstrip('/')}/webhook/{TOKEN}"
        log.info("Setting webhook to %s", webhook_url)
        await app_ptb.bot.set_webhook(webhook_url)

    async with app_ptb:
        await app_ptb.start()
        yield
        await app_ptb.stop()

from fastapi import FastAPI
api = FastAPI(lifespan=lifespan)

@api.post("/webhook/{token}")
async def telegram_webhook(token: str, request: Request):
    if token != TOKEN:
        return Response(status_code=HTTPStatus.FORBIDDEN)
    data = await request.json()
    update = Update.de_json(data, app_ptb.bot)
    await app_ptb.process_update(update)
    return Response(status_code=HTTPStatus.OK)

@api.get("/")
async def root():
    return {"status":"ok"}
