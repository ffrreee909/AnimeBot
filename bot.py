import asyncio
import hashlib
import logging
import os
import signal

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, ReplyKeyboardMarkup
from telegram.error import NetworkError, TelegramError
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from anime import SearchLimitReached, find_anime, recognize_character_trace, recognize_with_ai
from media import frames, media_type
from rate_limit import RateLimit
from user_stats import UserStats, owner_keyboard


LOG = logging.getLogger('animebot')
HELP = ('🎬 Пришли скриншот аниме или короткое видео до 20 МБ.\n'
        'Я найду название, дату выхода, рейтинг AniList и номер серии, если она известна.\n\n'
        'Для поиска кадры отправляются в сервисы trace.moe и AnimeTrace.')
requests = RateLimit(per_user=4, total=30)
active = set()
jobs = {}
control_limit = RateLimit(per_user=6, total=60)
START_BUTTON = "▶️ Старт"
STOP_BUTTON = "⏹ Стоп"
CONTROL_KEYBOARD = ReplyKeyboardMarkup([[START_BUTTON, STOP_BUTTON]], resize_keyboard=True, is_persistent=True)
MAX_ACTIVE = 2
PHOTO_DEADLINE = 95
VIDEO_DEADLINE = 180


async def reply(message, text, **kwargs):
    if kwargs.get('reply_markup') is CONTROL_KEYBOARD:
        kwargs['reply_markup'] = owner_keyboard(message.chat_id, CONTROL_KEYBOARD)
    try:
        return await message.reply_text(text, **kwargs)
    except NetworkError:
        LOG.warning('Telegram reply failed temporarily; retrying')
        await asyncio.sleep(1)
        return await message.reply_text(text, **kwargs)


async def start(update, context):
    context.user_data['paused'] = False
    if not control_limit.allow(update.effective_user.id):
        return
    if update.effective_message.text == START_BUTTON:
        await reply(update.effective_message, 'Бот активен.', reply_markup=CONTROL_KEYBOARD)
        return
    await show_help(update, context)


async def stop(update, context):
    context.user_data['paused'] = True
    task = jobs.get(update.effective_user.id)
    if task is not None and not task.done():
        task.cancel()
    if not control_limit.allow(update.effective_user.id):
        return
    await reply(update.effective_message, 'Бот на паузе. Нажми «Старт», чтобы продолжить.',
                reply_markup=CONTROL_KEYBOARD)


async def show_help(update, context):
    if context.user_data.get('paused'):
        await reply(update.effective_message, 'Бот на паузе. Нажми «Старт», чтобы продолжить.',
                    reply_markup=CONTROL_KEYBOARD)
        return
    LOG.info('Telegram start/help received')
    extra = ('\nЕсли поиск сцен не найдёт совпадения, кадры могут быть переданы Google Gemini '
             'для распознавания персонажей.') if os.environ.get('GEMINI_API_KEY') else ''
    await reply(update.effective_message, HELP + extra, reply_markup=CONTROL_KEYBOARD)


async def recognize(message):
    try:
        await reply(message, '🔎 Ищу аниме…')
        _, media_kind = media_type(message, ('photo', 'video', 'video_note', 'animation'))
        photo = media_kind == 'photo'
        images = await frames(message)
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            api_key = os.environ.get('GEMINI_API_KEY', '').strip()
            try:
                match = await asyncio.wait_for(
                    find_anime(client, images, require_consensus=not photo),
                    timeout=15 if photo else 45,
                )
            except (httpx.HTTPError, SearchLimitReached, TimeoutError) as error:
                LOG.info('Scene search ended (%s)', type(error).__name__)
                match = None
            suggestions = []
            if match is None:
                await reply(message, '🔍 Ищу персонажей…')
                try:
                    match, suggestions = await asyncio.wait_for(
                        recognize_character_trace(client, images), timeout=20 if photo else 45,
                    )
                except (httpx.HTTPError, ValueError, TimeoutError) as error:
                    LOG.info('Character catalog temporarily unavailable (%s)', type(error).__name__)
                    match = None
            if match is None and api_key:
                await reply(message, '🔍 Проверяю по персонажам и изображению…')
                try:
                    match = await asyncio.wait_for(
                        recognize_with_ai(client, images, api_key, suggestions), timeout=50 if photo else 85,
                    )
                except TimeoutError:
                    LOG.warning('AI verification exceeded its time budget')
                    await reply(message, 'Поиск занял слишком много времени. Не удалось подтвердить аниме. Попробуй другой кадр.')
                    return
                except SearchLimitReached as error:
                    await reply(message, str(error))
                    return
                except httpx.HTTPError as error:
                    status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                    LOG.warning('AI fallback failed (%s, status=%s)', type(error).__name__, status)
                    await reply(message, 'Распознавание по персонажам временно недоступно.')
                    return
        if not match:
            await reply(message, 'Совпадение со сценой не найдено. Пришли другой кадр из аниме. '
                                     'Если это фан-арт, портрет персонажа или сильно обработанный эдит, '
                                     'поиску сцен может не хватить исходных деталей.')
            return
        buttons = [InlineKeyboardButton('AniList', url=f'https://anilist.co/anime/{match.anime_id}')]
        if match.mal_id:
            buttons.append(InlineKeyboardButton('MyAnimeList', url=f'https://myanimelist.net/anime/{match.mal_id}'))
        await reply(message, match.message(), reply_markup=InlineKeyboardMarkup([buttons]),
                                 link_preview_options=LinkPreviewOptions(is_disabled=True))
    except httpx.HTTPStatusError as error:
        LOG.warning('Anime service returned %s', error.response.status_code)
        if error.response.status_code == 429:
            await reply(message, 'Лимит поискового сервиса временно исчерпан. Попробуй позже.')
        else:
            await reply(message, 'Поисковый сервис временно недоступен. Попробуй позже.')
    except ValueError as error:
        await reply(message, str(error) if type(error) is ValueError else 'Не удалось обработать файл или ответ сервиса.')
    except (httpx.HTTPError, OSError, TimeoutError, TelegramError) as error:
        LOG.warning('Recognition failed (%s)', type(error).__name__)
        await reply(message, 'Не удалось завершить поиск. Попробуй другое фото или короткий MP4.')


async def handle(update, context):
    message = update.effective_message
    user = update.effective_user
    if not user or user.is_bot:
        return
    if not requests.allow(user.id):
        await reply(message, 'Слишком много запросов. Подожди немного.')
        return
    if context.user_data.get('paused'):
        await reply(message, 'Бот на паузе. Нажми «Старт», чтобы продолжить.',
                    reply_markup=CONTROL_KEYBOARD)
        return
    if user.id in active:
        await reply(message, 'Предыдущее видео или фото ещё обрабатывается.')
        return
    if len(active) >= MAX_ACTIVE:
        await reply(message, 'Сейчас бот занят. Попробуй немного позже.')
        return
    active.add(user.id)
    _, kind = media_type(message, ('photo', 'video', 'video_note', 'animation'))
    LOG.info('Telegram recognition received (%s)', kind or 'unknown')

    async def process():
        try:
            await asyncio.wait_for(recognize(message),
                                   timeout=PHOTO_DEADLINE if kind == 'photo' else VIDEO_DEADLINE)
        except TimeoutError:
            LOG.warning('Recognition deadline reached (%s)', kind)
            await reply(message, 'Поиск занял слишком много времени. Попробуй отправить другой кадр или короткое видео.')
        finally:
            LOG.info('Telegram recognition finished (%s)', kind or 'unknown')
    task = context.application.create_task(process(), update=update)
    jobs[user.id] = task

    def release(done):
        if jobs.get(user.id) is done:
            jobs.pop(user.id, None)
            active.discard(user.id)

    task.add_done_callback(release)


async def log_error(update, context):
    LOG.error('Telegram update failed (%s)', type(context.error).__name__)


async def check_telegram_connection(application):
    try:
        info = await application.bot.get_webhook_info(read_timeout=10, connect_timeout=10)
        LOG.info('Telegram connection established; pending updates: %d; webhook configured: %s',
                 info.pending_update_count, bool(info.url))
        if info.last_error_date:
            LOG.info('Telegram reported a previous webhook delivery error')
    except TelegramError as error:
        LOG.warning('Telegram connection check unavailable (%s)', type(error).__name__)


def build_application(token):
    application = (Application.builder().token(token).connect_timeout(15).read_timeout(20)
                   .post_init(check_telegram_connection).build())
    UserStats("AnimeBot").install_ptb(application)
    private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE
    application.add_handler(CommandHandler('start', start, filters=private))
    application.add_handler(CommandHandler('help', show_help, filters=private))
    application.add_handler(CommandHandler('stop', stop, filters=private))
    application.add_handler(MessageHandler(private & filters.Text([START_BUTTON]), start))
    application.add_handler(MessageHandler(private & filters.Text([STOP_BUTTON]), stop))
    application.add_handler(MessageHandler(private & (filters.PHOTO | filters.VIDEO | filters.VIDEO_NOTE |
                                                      filters.ANIMATION | filters.Document.ALL), handle))
    application.add_handler(MessageHandler(private & ~filters.COMMAND, show_help))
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
