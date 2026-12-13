"""Assemble: user clip (1..user_last) -> rendered transition frames -> movie clip (from film_next, 60p -> 30p, 16:9 crop).
The transition (morph.py) already contains the overlapping footage (user slowing to rest, movie speeding up), see meta.json.
usage: assemble2.py S trans_dir out.mp4 [--crf 15] [--movie-vol 0.55]
"""
import os, json, argparse, subprocess, numpy as np, cv2
ap = argparse.ArgumentParser()
ap.add_argument("S"); ap.add_argument("trans_dir"); ap.add_argument("out")
ap.add_argument("--crf", type=int, default=15)
ap.add_argument("--movie-vol", type=float, default=0.55)
a = ap.parse_args()
S = a.S; FPS = 30
meta = json.load(open(os.path.join(a.trans_dir, "meta.json")))
W, H = meta["res"]; N = meta["n"]
user_ids = list(range(1, meta["user_last"] + 1))
movie_ids = list(range(meta["film_next"], 342, 2))
trans = [os.path.join(a.trans_dir, f"{k:04d}.png") for k in range(N)]
n_u, n_t, n_m = len(user_ids), N, len(movie_ids)
t_trans0 = n_u / FPS                      # output time of first transition frame
t_movie0 = (n_u + n_t) / FPS              # output time of first movie-clip frame
movie_time0 = (meta["film_next"] - 1) / 60.0
total = (n_u + n_t + n_m) / FPS
print(f"user 1..{meta['user_last']} ({n_u}f) + transition {n_t}f ({n_t / FPS:.2f}s) + movie {meta['film_next']}..341 step 2 ({n_m}f) = {total:.2f}s")

# ---- audio: user track plays on (reversed tail beyond its end), fading out across the transition;
#      movie track runs in real time so that it is exactly in sync once the movie clip proper starts, fading in during the transition.
aud = os.path.splitext(a.out)[0] + "_audio.wav"
user_dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
                                          "-of", "csv=p=0", f"{S}/in/video.mp4"]).decode().strip())
mov_start = t_movie0 - movie_time0        # output time at which movie audio t=0 plays
# equal-power-ish overlap around the moment movie audio becomes available (it must start at its own t=0 to stay in sync)
fade_in_st = max(mov_start, t_trans0 + 0.35 * n_t / FPS)
fade_out_st = max(t_trans0 + 0.30 * n_t / FPS, fade_in_st - 0.2)
fade_out_d = max(0.9, t_movie0 + 0.3 - fade_out_st)
tail = 1.5
fc = (
    f"[0:a]aresample=48000,pan=stereo|c0=c0|c1=c0,asplit[ua][ub];"
    f"[ub]atrim=start={max(0.0, user_dur - tail):.3f}:end={user_dur:.3f},asetpts=PTS-STARTPTS,areverse[tl];"
    f"[ua][tl]concat=n=2:v=0:a=1,atrim=0:{fade_out_st + fade_out_d + 0.1:.3f},"
    f"afade=t=out:st={fade_out_st:.3f}:d={fade_out_d:.3f}:curve=qsin[uext];"
    f"[1:a]aresample=48000,volume={a.movie_vol},adelay={int(round(mov_start * 1000))}:all=1,"
    f"afade=t=in:st={fade_in_st:.3f}:d={max(0.45, t_movie0 - fade_in_st):.3f}:curve=qsin[mov];"
    f"[uext][mov]amix=inputs=2:normalize=0:duration=longest,atrim=0:{total:.3f}[aout]"
)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{S}/in/video.mp4", "-i", f"{S}/in/movie.MOV",
                "-filter_complex", fc, "-map", "[aout]", "-c:a", "pcm_s16le", aud], check=True)

# ---- video
cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
       "-i", aud, "-map", "0:v", "-map", "1:a",
       "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
       "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-movflags", "+faststart",
       "-c:a", "aac", "-b:a", "192k", "-shortest", a.out]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for i in user_ids:
    p.stdin.write(cv2.resize(cv2.imread(f"{S}/frames/v/{i:04d}.png"), (W, H), interpolation=cv2.INTER_LANCZOS4).tobytes())
for f in trans:
    p.stdin.write(cv2.imread(f).tobytes())
for i in movie_ids:
    m = cv2.imread(f"{S}/frames/m/{i:04d}.png")[60:1230, 200:2280]
    p.stdin.write(cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).tobytes())
p.stdin.close(); p.wait()
print("wrote", a.out)
