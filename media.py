import asyncio
import math
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageFilter, ImageOps, ImageStat
from imageio_ffmpeg import get_ffmpeg_exe


MAX_MEDIA = 20_000_000
MAX_VIDEO_SECONDS = 180
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v', '.mpeg', '.mpg'}
AUDIO_EXTENSIONS = {'.mp3', '.wav', '.m4a', '.aac', '.ogg', '.opus', '.flac'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def media_type(message, media_types):
    for kind in media_types:
        value = getattr(message, kind, None)
        if value:
            return value[-1] if kind == 'photo' else value, kind
    document = message.document
    if document:
        extension = Path(document.file_name or '').suffix.lower()
        mime = document.mime_type or ''
        for kind, extensions in [('video', VIDEO_EXTENSIONS), ('audio', AUDIO_EXTENSIONS),
                                 ('photo', IMAGE_EXTENSIONS)]:
            if kind in media_types and (extension in extensions or mime.startswith(
                    ('image/' if kind == 'photo' else kind + '/'))):
                return document, kind
    return None, None


async def download(media, destination):
    if (media.file_size or 0) > MAX_MEDIA:
        raise ValueError('Файл больше 20 МБ. Пришли более короткий фрагмент.')
    remote = await media.get_file()
    await remote.download_to_drive(custom_path=destination, read_timeout=90)
    if destination.stat().st_size > MAX_MEDIA:
        raise ValueError('Файл больше 20 МБ.')


def jpeg(data):
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError('Изображение слишком большое.')
        image = ImageOps.exif_transpose(image)
        image.thumbnail((1000, 1000))
        with BytesIO() as result:
            image.convert('RGB').save(result, format='JPEG', quality=90)
            return result.getvalue()


async def extract_frame(source, target, second):
    process = await asyncio.create_subprocess_exec(
        get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-y', '-protocol_whitelist', 'file',
        '-threads', '2', '-ss', str(second), '-i', str(source), '-map', '0:v:0', '-frames:v', '1',
        '-vf', 'scale=1000:1000:force_original_aspect_ratio=decrease', str(target),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        if await asyncio.wait_for(process.wait(), timeout=20) == 0 and target.is_file():
            return jpeg(target.read_bytes())
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return None


def frame_quality(data):
    """Estimate usable visual detail, ignoring the outer border and watermarks."""
    with Image.open(BytesIO(data)) as image:
        gray = image.convert('L')
        gray.thumbnail((192, 192))
        width, height = gray.size
        core = gray.crop((max(1, width // 20), max(1, height // 10),
                          width - max(1, width // 20), height - max(1, height // 10)))
        if core.width < 8 or core.height < 8:
            return 0.0
        spread = ImageStat.Stat(core).stddev[0]
        entropy = core.entropy()
        edges = core.filter(ImageFilter.FIND_EDGES).crop((2, 2, core.width - 2, core.height - 2))
        histogram = edges.histogram()
        density = sum(histogram[25:]) / (edges.width * edges.height)
        if spread < 20 or entropy < 4 or density < 0.035:
            return 0.0
        return entropy * (0.2 + density)


async def probe_duration(source):
    process = await asyncio.create_subprocess_exec(
        get_ffmpeg_exe(), '-nostdin', '-protocol_whitelist', 'file', '-i', str(source),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=12)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    match = re.search(rb'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)', stderr)
    if match:
        hours, minutes, seconds = map(float, match.groups())
        return hours * 3600 + minutes * 60 + seconds
    return None


async def frames(message):
    media, kind = media_type(message, ('photo', 'video', 'video_note', 'animation'))
    if not media:
        raise ValueError('Пришли скриншот, видео или видеофайл.')
    with TemporaryDirectory() as folder:
        source = Path(folder) / 'input'
        await download(media, source)
        if kind == 'photo':
            return [jpeg(source.read_bytes())]
        duration = getattr(media, 'duration', None)
        if hasattr(duration, 'total_seconds'):
            duration = duration.total_seconds()
        if not duration:
            duration = await probe_duration(source)
        if duration and duration > MAX_VIDEO_SECONDS:
            raise ValueError('Видео длиннее трёх минут. Пришли короткий отрывок.')
        if duration and math.isfinite(duration) and duration > 0:
            sample_count = min(16, max(4, math.ceil(duration / 2)))
            positions = [duration * (index + 0.15) / sample_count for index in range(sample_count)]
        else:
            positions = [0, 1, 2, 4, 6, 9]
        found = []
        for index, second in enumerate(positions):
            target = Path(folder) / f'frame-{index}.jpg'
            image = await extract_frame(source, target, second)
            if image:
                found.append((second, frame_quality(image), image))
        if not found:
            raise ValueError('Не получилось извлечь кадры из видео.')
        # Pick the best frame from each time segment instead of sampling transitions.
        # Preserve chronological order and keep several distinct parts of the clip.
        selected = []
        segment_count = min(6, len(found))
        for index in range(segment_count):
            first = index * len(found) // segment_count
            last = (index + 1) * len(found) // segment_count
            candidate = max(found[first:last], key=lambda item: item[1])
            if candidate[1] > 0:
                selected.append(candidate[2])
        if not selected:
            raise ValueError('В ролике нет достаточно чётких кадров. Пришли другой фрагмент.')
        return selected
