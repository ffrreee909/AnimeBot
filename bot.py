import hashlib
import logging
import os
import signal

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from anime import SearchLimitReached, find_anime, recognize_character_trace, recognize_with_ai
from media import frames, media_type
from rate_limit import RateLimit


LOG = logging.getLogger('animebot')
HELP = ('🎬 Пришли скриншот аниме или короткое видео до 20 МБ.\n'
        'Я найду название, дату выхода, рейтинг AniList и номер серии, если она известна.\n\n'
        'Для поиска кадры отправляются в сервисы trace.moe и AnimeTrace.')
requests = RateLimit(per_user=4, total=30)
active = set()
MAX_ACTIVE = 2


async def start(update, context):
    extra = ('\nЕсли поиск сцен не найдёт совпадения, кадры могут быть переданы Google Gemini '
             'для распознавания персонажей.') if os.environ.get('GEMINI_API_KEY') else ''
    await update.effective_message.reply_text(HELP + extra)


async def recognize(message):
    await message.reply_text('🔎 Ищу аниме…')
    try:
        images = await frames(message)
        _, media_kind = media_type(message, ('photo', 'video', 'video_note', 'animation'))
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            api_key = os.environ.get('GEMINI_API_KEY', '').strip()
            try:
                match = await find_anime(client, images, require_consensus=media_kind != 'photo')
            except (httpx.HTTPError, SearchLimitReached):
                match = None
            suggestions = []
            if match is None:
                await message.reply_text('🔍 Ищу персонажей…')
                try:
                    match, suggestions = await recognize_character_trace(client, images)
                except (httpx.HTTPError, ValueError) as error:
                    LOG.info('Character catalog temporarily unavailable (%s)', type(error).__name__)
                    match = None
            if match is None and api_key:
                await message.reply_text('🔍 Проверяю по персонажам и изображению…')
                try:
                    match = await recognize_with_ai(client, images, api_key, suggestions)
                except SearchLimitReached as error:
                    await message.reply_text(str(error))
                    return
                except httpx.HTTPError as error:
                    status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                    LOG.warning('AI fallback failed (%s, status=%s)', type(error).__name__, status)
                    await message.reply_text('Распознавание по персонажам временно недоступно.')
                    return
        if not match:
            await message.reply_text('Совпадение со сценой не найдено. Пришли другой кадр из аниме. '
                                     'Если это фан-арт, портрет персонажа или сильно обработанный эдит, '
                                     'поиску сцен может не хватить исходных деталей.')
            return
        buttons = [InlineKeyboardButton('AniList', url=f'https://anilist.co/anime/{match.anime_id}')]
        if match.mal_id:
            buttons.append(InlineKeyboardButton('MyAnimeList', url=f'https://myanimelist.net/anime/{match.mal_id}'))
        await message.reply_text(match.message(), reply_markup=InlineKeyboardMarkup([buttons]),
                                 link_preview_options=LinkPreviewOptions(is_disabled=True))
    except httpx.HTTPStatusError as error:
        LOG.warning('Anime service returned %s', error.response.status_code)
        if error.response.status_code == 429:
            await message.reply_text('Лимит поискового сервиса временно исчерпан. Попробуй позже.')
        else:
            await message.reply_text('Поисковый сервис временно недоступен. Попробуй позже.')
    except ValueError as error:
        await message.reply_text(str(error) if type(error) is ValueError else 'Не удалось обработать файл или ответ сервиса.')
    except (httpx.HTTPError, OSError, TimeoutError, TelegramError) as error:
        LOG.warning('Recognition failed (%s)', type(error).__name__)
        await message.reply_text('Не удалось завершить поиск. Попробуй другое фото или короткий MP4.')


async def handle(update, context):
    message = update.effective_message
    user = update.effective_user
    if not user or user.is_bot:
        return
    if not requests.allow(user.id):
        await message.reply_text('Слишком много запросов. Подожди немного.')
        return
    if user.id in active:
        await message.reply_text('Предыдущее видео или фото ещё обрабатывается.')
        return
    if len(active) >= MAX_ACTIVE:
        await message.reply_text('Сейчас бот занят. Попробуй немного позже.')
        return
    active.add(user.id)
    async def process():
        try:
            await recognize(message)
        finally:
            active.discard(user.id)
    context.application.create_task(process(), update=update)


async def log_error(update, context):
    LOG.error('Telegram update failed (%s)', type(context.error).__name__)


def build_application(token):
    application = Application.builder().token(token).connect_timeout(15).read_timeout(30).build()
    private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE
    application.add_handler(CommandHandler('start', start, filters=private))
    application.add_handler(CommandHandler('help', start, filters=private))
    application.add_handler(MessageHandler(private & (filters.PHOTO | filters.VIDEO | filters.VIDEO_NOTE |
                                                      filters.ANIMATION | filters.Document.ALL), handle))
    application.add_handler(MessageHandler(private & ~filters.COMMAND, start))
    application.add_error_handler(log_error)
    return application


def main():
    token = os.environ.get('TELEGRAM_BOT_TOKEN', '').strip()
    if not token:
        raise SystemExit('Укажи TELEGRAM_BOT_TOKEN в переменных окружения.')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s %(message)s')
    for logger in ('httpx', 'httpcore', 'telegram'):
        logging.getLogger(logger).setLevel(logging.CRITICAL)
    stop_signals = None if os.name == 'nt' else (signal.SIGINT, signal.SIGTERM)
    try:
        application = build_application(token)
        external_url = os.environ.get('RENDER_EXTERNAL_URL', '').rstrip('/')
        if external_url:
            secret = os.environ.get('TELEGRAM_WEBHOOK_SECRET', '').strip()
            if not secret:
                raise SystemExit('Укажи TELEGRAM_WEBHOOK_SECRET в переменных окружения.')
            application.run_webhook(
                listen='0.0.0.0', port=int(os.environ.get('PORT', '10000')),
                url_path='telegram', webhook_url=external_url + '/telegram',
                secret_token=hashlib.sha256(secret.encode()).hexdigest(),
                allowed_updates=['message'], stop_signals=stop_signals, max_connections=10,
                bootstrap_retries=3,
            )
        else:
            application.run_polling(allowed_updates=['message'], stop_signals=stop_signals,
                                    bootstrap_retries=3)
    except TelegramError as error:
        LOG.error('Не удалось подключиться к Telegram (%s).', type(error).__name__)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
