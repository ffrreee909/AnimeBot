import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from telegram.error import NetworkError

from anime import AnimeMatch
from bot import START_BUTTON, active, handle, recognize, reply, start, stop


class RecognitionTests(unittest.IsolatedAsyncioTestCase):
    async def test_character_result_is_returned_without_ai_fallback(self):
        match = AnimeMatch(
            anime_id=123, episode=None, seconds=None, similarity=None,
            title='A Wild Last Boss Appeared!', release='27.09.2025',
            rating=74, episodes=12, mal_id=None, character='Dina',
            source='AnimeTrace single',
        )
        message = AsyncMock()
        with patch.dict(os.environ, {'GEMINI_API_KEY': 'test-key'}), \
                patch('bot.frames', new=AsyncMock(return_value=[b'frame'])), \
                patch('bot.media_type', return_value=(None, 'video')), \
                patch('bot.find_anime', new=AsyncMock(return_value=None)), \
                patch('bot.recognize_character_trace', new=AsyncMock(return_value=(match, []))), \
                patch('bot.recognize_with_ai', new=AsyncMock()) as ai:
            await recognize(message)

        ai.assert_not_awaited()
        response = message.reply_text.await_args_list[-1].args[0]
        self.assertIn('A Wild Last Boss Appeared!', response)
        self.assertIn('Dina', response)

    async def test_ai_fallback_runs_when_character_search_has_no_match(self):
        message = AsyncMock()
        with patch.dict(os.environ, {'GEMINI_API_KEY': 'test-key'}), \
                patch('bot.frames', new=AsyncMock(return_value=[b'frame'])), \
                patch('bot.media_type', return_value=(None, 'video')), \
                patch('bot.find_anime', new=AsyncMock(return_value=None)), \
                patch('bot.recognize_character_trace', new=AsyncMock(return_value=(None, []))), \
                patch('bot.recognize_with_ai', new=AsyncMock(return_value=None)) as ai:
            await recognize(message)

        ai.assert_awaited_once()
        self.assertIn('Совпадение со сценой не найдено', message.reply_text.await_args_list[-1].args[0])


    async def test_photo_deadline_releases_user_and_returns_message(self):
        message = AsyncMock()
        update = SimpleNamespace(effective_message=message,
                                 effective_user=SimpleNamespace(id=890123, is_bot=False))
        tasks = []
        def create_task(coro, **kwargs):
            task = asyncio.create_task(coro)
            tasks.append(task)
            return task

        async def slow_recognition(message):
            await asyncio.sleep(10)

        context = SimpleNamespace(application=SimpleNamespace(create_task=create_task), user_data={})
        with patch('bot.media_type', return_value=(None, 'photo')), \
                patch('bot.PHOTO_DEADLINE', 0.01), \
                patch('bot.recognize', new=slow_recognition):
            await handle(update, context)
            await tasks[0]

        self.assertNotIn(update.effective_user.id, active)
        self.assertIn('слишком много времени', message.reply_text.await_args.args[0])

    async def test_gemini_timeout_returns_user_facing_message(self):
        message = AsyncMock()
        with patch.dict(os.environ, {'GEMINI_API_KEY': 'test-key'}), \
                patch('bot.frames', new=AsyncMock(return_value=[b'frame'])), \
                patch('bot.media_type', return_value=(None, 'photo')), \
                patch('bot.find_anime', new=AsyncMock(return_value=None)), \
                patch('bot.recognize_character_trace', new=AsyncMock(return_value=(None, []))), \
                patch('bot.recognize_with_ai', new=AsyncMock(side_effect=TimeoutError)):
            await recognize(message)

        self.assertIn('слишком много времени', message.reply_text.await_args.args[0])

    async def test_telegram_reply_retries_transient_network_error(self):
        message = AsyncMock()
        message.reply_text.side_effect = [NetworkError('temporary'), 'sent']
        with patch('bot.asyncio.sleep', new=AsyncMock()):
            self.assertEqual(await reply(message, 'done'), 'sent')
        self.assertEqual(message.reply_text.await_count, 2)

    async def test_stop_cancels_job_and_start_resumes(self):
        message = AsyncMock()
        message.text = START_BUTTON
        user = SimpleNamespace(id=890124, is_bot=False)
        update = SimpleNamespace(effective_message=message, effective_user=user)
        tasks = []
        def create_task(coro, **kwargs):
            task = asyncio.create_task(coro)
            tasks.append(task)
            return task
        context = SimpleNamespace(application=SimpleNamespace(create_task=create_task), user_data={})
        async def slow_recognition(message):
            await asyncio.sleep(10)
        with patch('bot.media_type', return_value=(None, 'photo')), \
                patch('bot.recognize', new=slow_recognition):
            await handle(update, context)
            await stop(update, context)
            await asyncio.gather(*tasks, return_exceptions=True)
            self.assertNotIn(user.id, active)
            await handle(update, context)
            self.assertEqual(len(tasks), 1)
            await start(update, context)
            self.assertFalse(context.user_data['paused'])
            await handle(update, context)
            self.assertEqual(len(tasks), 2)
            tasks[-1].cancel()
            await asyncio.gather(tasks[-1], return_exceptions=True)
