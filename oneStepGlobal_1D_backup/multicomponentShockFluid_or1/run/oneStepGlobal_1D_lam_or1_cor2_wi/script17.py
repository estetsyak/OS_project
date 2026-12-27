#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Инициализация 1D-домена ZND-профилем (верификация п. 2 протокола).

Продукты задаются отдельными видами CO2 и H2O; поле Yprod НЕ создаётся
(lambda — только пост-обработочная величина: lam = (Y_CO2+Y_H2O)/0.49992).

Граничные условия:
  inlet  — «резервуар» хвостового состояния (за звуковой плоскостью): это точное
           продолжение бегущей ZND-волны влево за границу. Стенку не используем:
           она порождала бы волну разрежения, выедающую хвостовой участок.
  outlet — waveTransmissive (граница далеко позади окна наблюдения).

Запуск из КОРНЯ кейса (не из 0/):
    python3 znd_to_foam.py --dx 2e-6 --N 25000 --xf 0.005
"""
import argparse, os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

Ru = 8314.462
species = {
 'O2':  dict(W=31.9988,
   low =(3.21294, 1.12749e-3, -5.75615e-7, 1.31388e-9, -8.76855e-13, -1005.25, 6.03474),
   high=(3.69758, 6.13520e-4, -1.25884e-7, 1.77528e-11, -1.13644e-15, -1233.93, 3.18917)),
 'N2':  dict(W=28.0134,
   low =(3.29868, 1.40824e-3, -3.96322e-6, 5.64152e-9, -2.44486e-12, -1020.90, 3.95037),
   high=(2.92664, 1.48798e-3, -5.68476e-7, 1.00970e-10, -6.75335e-15, -922.798, 5.98053)),
 'CH4': dict(W=16.0428,
   low =(5.14988, -1.36710e-2, 4.91801e-5, -4.84744e-8, 1.66694e-11, -10246.6, -4.64132),
   high=(1.63543, 1.00844e-2, -3.36924e-6, 5.34973e-10, -3.15528e-14, -10005.6, 9.99370)),
 'CO2': dict(W=44.01,
   low =(2.27572, 9.92207e-3, -1.04091e-5, 6.86669e-9, -2.11728e-12, -48373.1, 10.1885),
   high=(4.45362, 3.14017e-3, -1.27841e-6, 2.39400e-10, -1.66903e-14, -48967.0, -0.955396)),
 'H2O': dict(W=18.0153,
   low =(3.38684, 3.47498e-3, -6.35470e-6, 6.96858e-9, -2.50659e-12, -30208.1, 2.59023),
   high=(2.67215, 3.05629e-3, -8.73026e-7, 1.20100e-10, -6.39162e-15, -29899.2, 6.86282)),
}
Tcommon = 1000.0
W_CH4, W_O2 = species['CH4']['W'], species['O2']['W']
W_CO2, W_H2O = species['CO2']['W'], species['H2O']['W']

def cp_k(sp, T):
    a = species[sp]['low'] if T < Tcommon else species[sp]['high']
    return Ru*(a[0]+a[1]*T+a[2]*T**2+a[3]*T**3+a[4]*T**4)/species[sp]['W']

def h_k(sp, T):
    a = species[sp]['low'] if T < Tcommon else species[sp]['high']
    return Ru*T*(a[0]+a[1]*T/2+a[2]*T**2/3+a[3]*T**3/4+a[4]*T**4/5+a[5]/T)/species[sp]['W']

# точная стехиометрия реакции CH4 + 2O2 = CO2 + 2H2O
Y0_CH4 = 0.1002
rO2    = 2*W_O2/W_CH4            # 3.98918
Y0_O2  = rO2*Y0_CH4              # 0.399716
Y0_N2  = 1.0 - Y0_CH4 - Y0_O2    # 0.500084
sCO2   = W_CO2/(W_CO2 + 2*W_H2O) # 0.549853
sH2O   = 1.0 - sCO2              # 0.450147
YPROD_MAX = (1 + rO2)*Y0_CH4     # 0.499916

Wmix = 1.0/sum(Y0k/W for Y0k, W in
               [(Y0_CH4, W_CH4), (Y0_O2, W_O2), (Y0_N2, species['N2']['W'])])
Rmix = Ru/Wmix
p0, T0 = 101325.0, 298.15
rho0 = p0/(Rmix*T0)
Af, Ta = 5.2e11, 14906.0
D = 2282.0

def thermo(lam, T):
    ych4 = Y0_CH4*(1-lam); yo2 = Y0_O2 - rO2*Y0_CH4*lam
    yprod = 1.0 - ych4 - yo2 - Y0_N2
    Y = {'CH4':ych4, 'O2':yo2, 'N2':Y0_N2, 'CO2':sCO2*yprod, 'H2O':sH2O*yprod}
    Cp = sum(Y[k]*cp_k(k, T) for k in Y)
    h  = sum(Y[k]*h_k(k, T) for k in Y)
    return Y, Cp, h, Cp - Rmix

def vN_state(D):
    m = rho0*D
    h0 = thermo(0.0, T0)[2]
    def resid(v):
        p2 = p0 + m*m*(1/rho0 - v)
        u2 = m*v
        target = (D**2 - u2**2)/2.0
        T2 = brentq(lambda T: thermo(0.0, T)[2]-h0-target, 250.0, 9000.0)
        return Rmix*T2/v - p2
    v2 = brentq(resid, 1/25.0, 1/2.5)
    p2 = p0 + m*m*(1/rho0 - v2)
    u2 = m*v2
    T2 = brentq(lambda T: thermo(0.0, T)[2]-h0-(D**2-(m*v2)**2)/2.0, 250.0, 9000.0)
    return dict(rho=1/v2, u=u2, p=p2, T=T2)

def rhs(t, z):
    rho, u, p, lam = z
    T = p/(rho*Rmix)
    Y, Cp, h, Cv = thermo(lam, T)
    C_CH4 = rho*Y['CH4']/W_CH4
    C_O2  = rho*Y['O2']/W_O2
    om    = Af*C_CH4*C_O2**2*np.exp(-Ta/T)
    dlam  = om/C_CH4
    G = sum({'CH4':-Y0_CH4, 'O2':-rO2*Y0_CH4, 'N2':0.0,
             'CO2':sCO2*YPROD_MAX, 'H2O':sH2O*YPROD_MAX}[k]*h_k(k, T)
            for k in ('CH4','O2','N2','CO2','H2O'))
    A = (-Rmix*u*G*dlam/Cp)/(Rmix*T - u*u*(1.0 - Rmix/Cp))
    return [-rho*A/u, A, -rho*u*A, dlam]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dx', type=float, default=2e-6)
    ap.add_argument('--N',  type=int,   default=25000)
    ap.add_argument('--xf', type=float, default=0.005)
    a = ap.parse_args()
    dx, N = a.dx, a.N
    xf = round(a.xf/dx)*dx

    # --- ZND-интегрирование до звуковой плоскости (u_sf -> c) ---
    s = vN_state(D)
    def sonic(t, z):
        T = z[2]/(z[0]*Rmix)
        Y, Cp, h, Cv = thermo(z[3], T)
        return z[1] - np.sqrt(Cp/(Cp - Rmix)*Rmix*T)
    sonic.terminal = True; sonic.direction = 1
    sol = solve_ivp(rhs, [0, 2e-4], [s['rho'], s['u'], s['p'], 0.0],
                    method='Radau', rtol=1e-10, atol=[1e-10, 1e-8, 1e-3, 1e-14],
                    events=[sonic], max_step=1e-8)
    t, y = sol.t, sol.y
    x = np.concatenate([[0.0], np.cumsum(np.diff(t)*0.5*(y[1,1:]+y[1,:-1]))])
    T_p   = y[2]/(y[0]*Rmix)
    u_lab = D - y[1]
    lam_p = y[3]
    p_p   = y[2]
    p_t, T_t, u_t, lam_t = p_p[-1], T_p[-1], u_lab[-1], lam_p[-1]
    Yt, Cp_t, h_t, Cv_t = thermo(lam_t, T_t)
    c_t = np.sqrt(Cp_t/(Cp_t - Rmix)*Rmix*T_t)
    print(f"фронт на x_f = {xf*1e3:.2f} мм; профиль до xi = {x[-1]*1e6:.0f} мкм "
          f"(lam = {lam_t:.4f})")
    print(f"патч/резервуар: p = {p_t/1e6:.4f} МПа, T = {T_t:.1f} К, "
          f"rho = {p_t/(Rmix*T_t):.4f}, u_lab = {u_t:.1f} м/с")
    print(f"контроль: u_lab + c = {u_t + c_t:.1f} м/с (должно быть = D = {D})")
    print(f"Y_CO2(1) = {sCO2*YPROD_MAX:.6f}, Y_H2O(1) = {sH2O*YPROD_MAX:.6f}, "
          f"YPROD_MAX = {YPROD_MAX:.5f}")

    # хвостовое состояние (inlet-резервуар) в массовых долях
    Y_in = {'CH4': Y0_CH4*(1-lam_t), 'O2': Y0_O2 - rO2*Y0_CH4*lam_t,
            'CO2': sCO2*YPROD_MAX*lam_t, 'H2O': sH2O*YPROD_MAX*lam_t}

    # --- профили на центры ячеек ---
    xc = (np.arange(N) + 0.5)*dx
    ahead = xc >= xf
    xi = xf - xc[~ahead]
    P  = np.full(N, p0);  Tt = np.full(N, T0);  U = np.zeros(N)
    L  = np.zeros(N)
    P[~ahead]  = np.interp(xi, x, p_p,   left=p_p[0],  right=p_t)
    Tt[~ahead] = np.interp(xi, x, T_p,   left=T_p[0],  right=T_t)
    U[~ahead]  = np.interp(xi, x, u_lab, left=u_lab[0],right=u_t)
    L[~ahead]  = np.interp(xi, x, lam_p, left=0.0,     right=lam_t)

    YCH4 = np.where(ahead, Y0_CH4, Y0_CH4*(1 - L))
    YO2  = np.where(ahead, Y0_O2,  Y0_O2 - rO2*Y0_CH4*L)
    YCO2 = np.where(ahead, 0.0,    sCO2*YPROD_MAX*L)
    YH2O = np.where(ahead, 0.0,    sH2O*YPROD_MAX*L)
    YN2  = np.full(N, Y0_N2)

    Ysum = YCH4 + YO2 + YCO2 + YH2O + YN2
    print(f"контроль сумм Y: min = {Ysum.min():.6f}, max = {Ysum.max():.6f}")

    # --- запись полей ---
    def write_foam(fname, cls, dims, internal, inlet_bc, outlet_bc):
        obj = os.path.basename(fname)
        with open(fname, 'w') as f:
            f.write(f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    location    "0";
    object      {obj};
}}
dimensions      {dims};
internalField   {internal};
boundaryField
{{
    inlet
    {{
{inlet_bc}
    }}
    outlet
    {{
{outlet_bc}
    }}
    empty
    {{
        type empty;
    }}
}}

""")

    def lst(vals):
        return (f"nonuniform List<scalar> {len(vals)}\n(\n"
                + "\n".join(f"{v:.8e}" for v in vals) + "\n)")

    def lst_vec(us):
        return (f"nonuniform List<vector> {len(us)}\n(\n"
                + "\n".join(f"({u:.8e} 0 0)" for u in us) + "\n)")

    zg  = "        type zeroGradient;"
    fvU = f"        type fixedValue;\n        value uniform ({u_t:.6f} 0 0);"
    fvP = f"        type fixedValue;\n        value uniform {p_t:.8e};"
    fvT = f"        type fixedValue;\n        value uniform {T_t:.6f};"

    def fvY(v):
        return f"        type fixedValue;\n        value uniform {v:.8e};"

    os.makedirs('0', exist_ok=True)
    write_foam('0/p', 'volScalarField', '[1 -1 -2 0 0 0 0]', lst(P), fvP,
               ("        type            waveTransmissive;\n"
                "        gamma           1.378;\n"
                "        fieldInf        101325;\n"
                "        lInf            0.02;\n"
                "        value           uniform 101325;"))
    write_foam('0/T', 'volScalarField', '[0 0 0 1 0 0 0]', lst(Tt), fvT, zg)
    write_foam('0/U', 'volVectorField', '[0 1 -1 0 0 0 0]', lst_vec(U), fvU, zg)
    write_foam('0/CH4', 'volScalarField', '[0 0 0 0 0 0 0]', lst(YCH4), fvY(Y_in['CH4']), zg)
    write_foam('0/O2',  'volScalarField', '[0 0 0 0 0 0 0]', lst(YO2),  fvY(Y_in['O2']),  zg)
    write_foam('0/CO2', 'volScalarField', '[0 0 0 0 0 0 0]', lst(YCO2), fvY(Y_in['CO2']), zg)
    write_foam('0/H2O', 'volScalarField', '[0 0 0 0 0 0 0]', lst(YH2O), fvY(Y_in['H2O']), zg)
    write_foam('0/N2', 'volScalarField', '[0 0 0 0 0 0 0]',
               f"uniform {Y0_N2:.8f}", fvY(Y0_N2), zg)
    write_foam('0/Ydefault', 'volScalarField', '[0 0 0 0 0 0 0]',
               f"uniform {Y0_N2:.8f}", fvY(Y0_N2), zg)

    print("записано: p, T, U, CH4, O2, CO2, H2O, N2, Ydefault (Yprod — нет)")
    print(f"inlet-резервуар: U = ({u_t:.1f} 0 0), CH4 = {Y_in['CH4']:.6f}, "
          f"O2 = {Y_in['O2']:.6f}, CO2 = {Y_in['CO2']:.6f}, H2O = {Y_in['H2O']:.6f}")

if __name__ == '__main__':
    main()
