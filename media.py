import asyncio
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps
from imageio_ffmpeg import get_ffmpeg_exe


MAX_MEDIA = 20_000_000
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
        '-ss', str(second), '-i', str(source), '-map', '0:v:0', '-frames:v', '1',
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
        positions = [duration * fraction for fraction in (0.15, 0.40, 0.65, 0.90)] if duration else [0, 2, 5, 9]
        found = []
        for index, second in enumerate(positions):
            target = Path(folder) / f'frame-{index}.jpg'
            image = await extract_frame(source, target, second)
            if image:
                found.append(image)
        if not found:
            raise ValueError('Не получилось извлечь кадры из видео.')
        return found
