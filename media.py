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


async def sample_video(source, folder, duration):
    count = min(48, max(6, math.ceil(duration * 1.5))) if duration else 12
    fps = count / duration if duration else 1
    process = await asyncio.create_subprocess_exec(
        get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-y', '-protocol_whitelist', 'file',
        '-threads', '2', '-i', str(source), '-map', '0:v:0', '-an',
        '-vf', f'fps={fps:.4f},scale=1000:1000:force_original_aspect_ratio=decrease',
        '-frames:v', str(count), str(Path(folder) / 'sample-%03d.jpg'),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        await asyncio.wait_for(process.wait(), timeout=45)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return [jpeg(path.read_bytes()) for path in sorted(Path(folder).glob('sample-*.jpg'))]


def visual_signature(data):
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
        core = image.crop((width // 10, height // 4, width - width // 10, height - height // 4))
        return core.convert('RGB').resize((12, 12)).tobytes()


def signature_distance(first, second):
    return sum(abs(a - b) for a, b in zip(first, second)) / (len(first) * 255)


def select_frames(images):
    candidates = [(index, frame_quality(image), visual_signature(image), image) for index, image in enumerate(images)]
    candidates = [candidate for candidate in candidates if candidate[1] > 0]
    if not candidates:
        return []
    # Keep an informative first scene. Then prioritize novel images and time coverage.
    selected = [max(candidates[:min(3, len(candidates))], key=lambda item: item[1])]
    while len(selected) < min(10, len(candidates)):
        remaining = [item for item in candidates if item not in selected]
        def diversity(item):
            novelty = min(signature_distance(item[2], other[2]) for other in selected)
            time_distance = min(abs(item[0] - other[0]) for other in selected) / max(1, len(images))
            return novelty * (1 + min(item[1], 3) / 8) + 0.25 * time_distance
        best = max(remaining, key=diversity)
        if diversity(best) < 0.045:
            break
        selected.append(best)
    return [item[3] for item in sorted(selected, key=lambda item: item[0])]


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
        # Telegram reports a whole number of seconds; the file metadata is more precise.
        actual_duration = await probe_duration(source)
        duration = actual_duration or duration
        if duration and duration > MAX_VIDEO_SECONDS:
            raise ValueError('Видео длиннее трёх минут. Пришли короткий отрывок.')
        duration = duration if duration and math.isfinite(duration) and duration > 0 else None
        found = await sample_video(source, folder, duration)
        if not found:
            raise ValueError('Не получилось извлечь кадры из видео.')
        selected = select_frames(found)
        if not selected:
            raise ValueError('В ролике нет достаточно чётких кадров. Пришли другой фрагмент.')
        return selected
