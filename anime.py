from dataclasses import dataclass

import httpx


TRACE_URL = 'https://api.trace.moe/search'
ANILIST_URL = 'https://graphql.anilist.co'
MIN_SIMILARITY = 0.90
ANILIST_QUERY = '''query ($id: Int!) {
  Media(id: $id, type: ANIME) {
    id title { romaji english native }
    startDate { year month day }
    averageScore episodes siteUrl idMal
  }
}'''


@dataclass(frozen=True)
class AnimeMatch:
    anime_id: int
    episode: int | float | None
    seconds: float
    similarity: float
    title: str
    release: str
    rating: int | None
    episodes: int | None
    mal_id: int | None

    def message(self):
        return (f'🎬 {self.title}\n\n'
                f'📅 Дата выхода: {self.release}\n'
                f'⭐ Рейтинг AniList: {self.rating if self.rating is not None else "нет оценок"}'
                f'{"/100" if self.rating is not None else ""}\n'
                f'📺 Серия: {self.episode if self.episode is not None else "не определена"}\n'
                f'⏱ Сцена: {int(self.seconds // 60):02d}:{int(self.seconds % 60):02d}\n'
                f'🔍 Сходство кадров: {self.similarity:.1%}\n\n'
                'Источник рейтинга: AniList · Поиск сцены: trace.moe')


def release_date(date):
    if not date or not date.get('year'):
        return 'неизвестна'
    if date.get('month') and date.get('day'):
        return f'{date["day"]:02d}.{date["month"]:02d}.{date["year"]}'
    if date.get('month'):
        return f'{date["month"]:02d}.{date["year"]}'
    return str(date['year'])


async def find_anime(client: httpx.AsyncClient, images: list[bytes]):
    best = None
    for image in images:
        response = await client.post(TRACE_URL, content=image, headers={'Content-Type': 'image/jpeg'})
        response.raise_for_status()
        body = response.json()
        if body.get('error'):
            raise ValueError('Сервис распознавания временно недоступен.')
        for candidate in body.get('result', []):
            if not isinstance(candidate.get('anilist'), int):
                continue
            similarity = candidate.get('similarity')
            if not isinstance(similarity, (float, int)) or not 0 <= similarity <= 1:
                continue
            if best is None or similarity > best['similarity']:
                best = candidate
        if best and best['similarity'] >= 0.97:
            break
    if not best or best['similarity'] < MIN_SIMILARITY:
        return None

    response = await client.post(ANILIST_URL, json={
        'query': ANILIST_QUERY, 'variables': {'id': best['anilist']},
    })
    response.raise_for_status()
    body = response.json()
    meta = (body.get('data') or {}).get('Media')
    if not meta:
        raise ValueError('Аниме найдено, но каталог временно не выдаёт его данные.')
    titles = meta.get('title') or {}
    title = titles.get('english') or titles.get('romaji') or titles.get('native')
    if not title:
        raise ValueError('В каталоге не удалось получить название.')
    episode = best.get('episode')
    if not isinstance(episode, (int, float)):
        episode = best.get('episode_start')
    return AnimeMatch(
        anime_id=best['anilist'], episode=episode,
        seconds=max(0, float(best.get('from') or 0)), similarity=best['similarity'],
        title=title, release=release_date(meta.get('startDate')),
        rating=meta.get('averageScore'), episodes=meta.get('episodes'), mal_id=meta.get('idMal'),
    )
