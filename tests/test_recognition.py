import os
import unittest
from unittest.mock import AsyncMock, patch

from anime import AnimeMatch
from bot import recognize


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
