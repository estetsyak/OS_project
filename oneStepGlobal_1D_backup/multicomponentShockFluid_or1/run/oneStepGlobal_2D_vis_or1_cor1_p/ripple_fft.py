#!/usr/bin/env python3
import numpy as np, glob

dy = 0.3125e-3      # шаг сетки, м
win = 64            # окно скользящего среднего: 64 точки * 0.0625 мм = 4 мм

files = sorted(glob.glob('postProcessing/frontY030/*/*') +
               glob.glob('postProcessing/frontY031/*/*'))
if not files:
    raise SystemExit('Нет файлов: проверьте postProcessing/frontY030 и frontY031')

for f in files:
    rows = [l.split() for l in open(f)
            if not l.lstrip().startswith(('#','%')) and l.strip()]
    if len(rows) < 100:
        continue
    d = np.array([[float(v) for v in r] for r in rows])
    s = d[:, 0]
    p = d[:, -2]
    n = len(p)
    ds = s[1] - s[0]

    # убираем крупный тренд: вычитаем скользящее среднее
    kernel = np.ones(win) / win
    trend = np.convolve(np.pad(p, win//2, mode='edge'), kernel, mode='same')[win//2:win//2+n]
    dp = p - trend

    F = np.abs(np.fft.rfft(dp * np.hanning(n)))
    k = np.fft.rfftfreq(n, d=ds)
    lam = np.where(k > 0, 1.0/np.maximum(k, 1e-12), np.inf)

    # интересуемся рябью: 0.3–10 мм
    band = (lam >= 0.3e-3) & (lam <= 10e-3)
    if not band.any():
        print(f'{f}: рябь в диапазоне 0.3-10 мм не найдена')
        continue
    ib = np.where(band)[0]
    top = ib[np.argsort(F[ib])[::-1][:5]]   # топ-5 пиков в полосе
    print(f'\n{f}: точек {n}, окно тренда {win*ds*1e3:.2f} мм')
    for j in top[:3]:
        r = lam[j]/dy
        r0 = round(r)
        print(f'  пик: lambda = {lam[j]*1e3:.4f} мм, lambda/dy = {r:.2f} '
              f'(кратность {r0}, отклонение {abs(r-r0)/r0*100:.1f}%), '
              f'амплитуда {F[j]:.2e}')
