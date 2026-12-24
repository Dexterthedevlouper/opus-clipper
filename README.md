# AI Video Clipper

Turns a YouTube video or MP4 into 3 to 5 vertical (1080x1920) clips with styled captions, zooms,
silence cuts, sound effects and a hook title.
Downloading, transcription and rendering run on your computer. Only the transcript text is sent
to the AI provider you choose (Google Gemini or OpenRouter), which picks the clips.

## Install (Windows PowerShell)

You need Python 3.10 or newer and FFmpeg. If FFmpeg is missing, install it, then reopen PowerShell:

```powershell
winget install Gyan.FFmpeg
```

YouTube downloads also need Node.js 22+ or Deno. Skip this if `node --version` works:

```powershell
winget install OpenJS.NodeJS.LTS
```

Open PowerShell in this folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Python 3.15, use these two commands instead of the last one. One optional part of faster-whisper
has no Python 3.15 version yet, and this installs everything except that part:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-py315.txt
.\.venv\Scripts\python.exe -m pip install --no-deps faster-whisper==1.2.1
```

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --server.maxUploadSize 2048
```

The app opens at http://localhost:8501. Press Ctrl+C in PowerShell to stop it.

## Shared version on Streamlit Community Cloud

Deploy this repository with `app.py` as the main file and Python 3.12. `packages.txt` installs FFmpeg
and caption fonts. On Community Cloud:

- Each visitor enters their own API key. It is kept only for their session, and keys stored on the
  server are ignored.
- One video is processed at a time. Other visitors wait in line.
- Uploads are limited to 300 MB, and files are deleted after about an hour.
- YouTube often blocks downloads from cloud servers. If that happens, upload the MP4 instead.

## Caption styles and effects

Pick one of eight fonts from the samples on the page, or let the AI match a font to each clip. Size,
position and colours can be changed, and the preview updates as you go. Every effect has its own switch.

After the clips are made, change any setting and press **Apply the style above to these clips**. This
renders them again without using the AI or your key.

## Framing

- **Smart**: follows faces. When people or text do not fit, it shows more of the picture over a
  blurred background.
- **Full video**: always shows the whole picture over a blurred background.
- **Fill screen**: fills the screen with the middle of the picture and cuts off the sides.

## API key

Get a free Gemini key at https://aistudio.google.com/apikey and paste it into the sidebar.
To avoid pasting it each time, put it in a `.env` file:

```powershell
Copy-Item .env.example .env
notepad .env
```

The listed Gemini models had a free tier in December 2026. If billing is enabled on your Google
project, requests are charged. On the free tier, Google may use what you send to improve its products.
For OpenRouter, get a key at https://openrouter.ai/keys. The app lists its current free models.

## Long videos on a slow CPU

- The first run downloads the Whisper model (about 150 MB for base, 500 MB for small).
- The sidebar has a transcription time limit, 30 minutes by default. When it runs out, clips come from
  the part already transcribed.
- For more speed, choose `tiny` or `base`. For better accuracy, choose `small`.
- Finished transcripts are saved, so running the same video again skips that step.

## Problems

| Message | Fix |
| --- | --- |
| ffmpeg not found | Install FFmpeg as above and reopen PowerShell |
| YouTube download failed | `.\.venv\Scripts\python.exe -m pip install -U "yt-dlp[default]"` |
| YouTube asks for a sign-in | Wait and retry, or upload the MP4 |
| Free limit was reached | Wait, or pick another model |
| Did not return usable clips | Try again, or pick another model |

## Files

- `app.py`: the Streamlit page
- `downloader.py`: YouTube download and MP4 checks
- `transcriber.py`: local speech to text
- `clipper_ai.py`: clip selection with Gemini or OpenRouter
- `captions.py`: caption fonts, styles and previews
- `effects.py`: silence cuts, zooms and sound effects
- `framing.py`: chooses what the vertical frame shows, using free face and text detection
- `renderer.py`: puts each clip together with FFmpeg
- `models/`: small detection models from OpenCV Zoo, with their open licences
- `fonts/`: the caption fonts, with their open licences
- `work/`: source videos and transcripts. `output/`: finished clips. Both can be deleted to free space.

The crop keeps the centre of the frame and does not follow faces. Only use videos you have the
rights to reuse.
