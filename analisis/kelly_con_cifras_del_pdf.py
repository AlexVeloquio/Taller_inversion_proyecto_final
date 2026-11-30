"""Kelly ilustrativo con las cifras impresas en el PDF (in-sample, moneda local)."""
import numpy as np, pandas as pd
A = ["SIVE-SE","RHM-DE","005930-KR","SAP-DE","ASMLN-MX","9984-JP","6861-JP","6506-JP","6954-JP","2330-TW"]
FA, ANIOS, T = 260.2, 5.0, 1301
filas8 = [
 [1.21712,0.01612,0.05079,0.02139,0.02812,0.06667,0.01361,0.05323],
 [0.01612,0.18995,0.00111,0.01912,-0.00076,0.00935,0.01323,0.01016],
 [0.05079,0.00111,0.16701,0.00335,0.02114,0.09084,0.04286,0.07202],
 [0.02139,0.01912,0.00335,0.08435,0.01050,0.01265,0.01232,0.01175],
 [0.02812,-0.00076,0.02114,0.01050,0.16980,0.01334,0.01316,0.02096],
 [0.06667,0.00935,0.09084,0.01265,0.01334,0.30581,0.08110,0.11140],
 [0.01361,0.01323,0.04286,0.01232,0.01316,0.08110,0.11664,0.09086],
 [0.05323,0.01016,0.07202,0.01175,0.02096,0.11140,0.09086,0.18943],
 [0.03208,0.01200,0.06043,0.00834,0.01515,0.09216,0.07930,0.12152],
 [0.02226,0.00752,0.05238,0.01562,0.01894,0.06969,0.04035,0.05659]]
vol = pd.Series([1.1032,0.4358,0.4087,0.2904,0.4121,0.5530,0.3415,0.4352,0.3669,0.3035], A)
S = np.zeros((10,10)); S[:, :8] = np.array(filas8); S[:8, 8:] = S[8:, :8].T
S[8,8], S[9,9] = vol.iloc[8]**2, vol.iloc[9]**2
S[8,9] = S[9,8] = 0.41 * vol.iloc[8] * vol.iloc[9]          # ρ=0.41 leído del heatmap
assert np.allclose(S, S.T); print("autovalor mínimo Σ reconstruida:", np.linalg.eigvalsh(S).min().round(4))
media_d = pd.Series([0.2249,0.2332,0.1309,0.0444,0.0736,0.1615,0.0279,0.0178,0.0354,0.1242], A) / 100
cagr = pd.Series([2.34,66.91,29.47,7.61,11.32,30.81,1.52,-4.74,2.54,31.93], A) / 100
mu = media_d * FA                                           # media aritmética anual (lo que pide Kelly)
w_fit = np.array([6.78,25.00,6.53,7.39,7.58,11.22,5.00,5.00,5.00,20.49]) / 100
w_ew = np.full(10, 0.1)
print(f"σ_p Máx Fitness reconstruida: {np.sqrt(w_fit@S@w_fit):.4f}  (PDF: 0.2286)")
print(f"σ_p Equiponderado reconstruida: {np.sqrt(w_ew@S@w_ew):.4f}  (PDF: 0.2447)")
for rf in (0.0, 0.0619):
    t = mu / (vol / np.sqrt(ANIOS))
    f1 = (mu - rf) / vol**2
    tab = pd.DataFrame({"mu_arit": mu, "CAGR": cagr, "arrastre σ²/2": vol**2/2, "vol": vol,
                        "t(mu)": t, "Kelly f*": f1, "½ Kelly": f1/2})
    print(f"\n=== rf = {rf:.2%} ===\n", tab.round(3).to_string())
    wk = np.linalg.solve(S, mu.values - rf)
    print("Kelly multivariado sin restricciones w*=Σ⁻¹(μ−rf):")
    print(pd.Series(wk, A).round(2).to_string(), f"\n  exposición bruta Σ|w| = {np.abs(wk).sum():.2f}x, neta Σw = {wk.sum():.2f}x")
    for nom, w in (("Máx Fitness", w_fit), ("Equiponderado", w_ew)):
        mp, sp = w @ mu.values, np.sqrt(w @ S @ w)
        fp = (mp - rf) / sp**2
        print(f"  {nom}: μ_arit={mp:.4f} w'CAGR={w@cagr.values:.4f} σ={sp:.4f} → Kelly del portafolio f*={fp:.2f}x, ½K={fp/2:.2f}x")
# probabilidad de que la riqueza caiga alguna vez a x·W0 con fracción c de Kelly: x^(2/c − 1)
print("\nP(caer alguna vez al 50% del capital) por fracción de Kelly:")
for c in (1, 0.5, 0.25): print(f"  c={c}: {0.5**(2/c-1):.2%}")
print("Crecimiento relativo al de Kelly completo g(c)/g* = c(2−c):", {c: round(c*(2-c),3) for c in (1,0.5,0.25)})
# Error estándar de μ y del Kelly
se = vol/np.sqrt(ANIOS)
print("\nIC95% de μ_arit (anual):"); print(pd.DataFrame({"mu":mu,"-1.96se":mu-1.96*se,"+1.96se":mu+1.96*se}).round(3).to_string())
# HHI y concentración temática del Máx Fitness
print("\nHHI Máx Fitness:", round((w_fit**2).sum(),4), " N_ef:", round(1/(w_fit**2).sum(),2))
semis = ["SIVE-SE","005930-KR","ASMLN-MX","9984-JP","2330-TW"]; jap = ["9984-JP","6861-JP","6506-JP","6954-JP"]
ws = pd.Series(w_fit, A); print("Semis/IA:", round(ws[semis].sum(),4), " Japón:", round(ws[jap].sum(),4), " Automatización JP:", round(ws[["6861-JP","6506-JP","6954-JP"]].sum(),4))
rc = w_fit * (S @ w_fit) / np.sqrt(w_fit@S@w_fit); rc = rc/rc.sum()
print("Contribución al riesgo Máx Fitness:"); print(pd.DataFrame({"peso":w_fit,"%riesgo":rc,"ratio":rc/w_fit},index=A).round(3).to_string())
dr = (w_fit@vol.values)/np.sqrt(w_fit@S@w_fit); dr_ew=(w_ew@vol.values)/np.sqrt(w_ew@S@w_ew)
print(f"Ratio de diversificación: Máx Fitness {dr:.3f} | EW {dr_ew:.3f}")
C = S/np.outer(vol,vol)
print("Corr media Asia–Europa:", round(np.mean([C[A.index(a),A.index(e)] for a in ["005930-KR","9984-JP","6861-JP","6506-JP","6954-JP","2330-TW"] for e in ["RHM-DE","SAP-DE","SIVE-SE"]]),3))
print("Corr media dentro de Asia:", round(np.mean([C[A.index(a),A.index(b)] for i,a in enumerate(["005930-KR","9984-JP","6861-JP","6506-JP","6954-JP","2330-TW"]) for b in ["005930-KR","9984-JP","6861-JP","6506-JP","6954-JP","2330-TW"][i+1:]]),3))
print("Corr ASML(SIC) con TSMC/Samsung:", round(C[4,9],3), round(C[4,2],3))

# ── Ilustración del diseño propuesto con las cifras del PDF (sin momentum: IC = 0) ──
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from opt_portafolio import estimadores as E, kelly as K
for prima in (0.03, 0.05, 0.07):
    pi = E.prior_equilibrio(S, prima)
    techo = K.topes_kelly(pi, S, 0.5, 0.25)
    e_k = K.exposicion_kelly(w_ew, pi, S, 0.5)
    print(f"\nPrima {prima:.0%}: exposición ½ Kelly (mezcla 1/N) = {e_k:.2f} | vol objetivo 20% → {0.20/np.sqrt(w_ew@S@w_ew):.2f}")
    print(pd.DataFrame({"prior π (exceso)": pi, "f* = π/σ²": pi/np.diag(S), "techo ½K (cap 25%)": techo}, index=A).round(3).to_string())

print("\n=== Prior de Sharpe constante (default propuesto), IC = 0, ½ Kelly ===")
for sr in (0.10, 0.20, 0.30):
    pi = sr * np.sqrt(np.diag(S))
    techo = K.topes_kelly(pi, S, 0.5, 0.25)
    for nom, w in (("1/N", w_ew), ("Máx Fitness", w_fit)):
        e_k = K.exposicion_kelly(w, pi, S, 0.5)
        dr = (w @ np.sqrt(np.diag(S))) / np.sqrt(w @ S @ w)
        print(f"SR {sr:.2f} | {nom}: Sharpe implícito portafolio = {sr*dr:.2f} → exposición ½K = {e_k:.2f}")
    print("  techos ½K por activo:", dict(zip(A, techo.round(3))))
