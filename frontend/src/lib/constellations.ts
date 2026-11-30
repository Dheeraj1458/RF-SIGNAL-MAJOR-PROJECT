/**
 * Ideal (noise-free) reference constellations, normalised to unit average symbol energy.
 * These are textbook symbol positions computed analytically - NOT measured or model output.
 */

export interface ConstellationPoint {
  i: number;
  q: number;
  symbol: number;
}

export type ReferenceScheme = "BPSK" | "QPSK" | "8PSK" | "PAM4" | "QAM16" | "QAM64";

export const referenceSchemes: ReferenceScheme[] = ["BPSK", "QPSK", "8PSK", "PAM4", "QAM16", "QAM64"];

function psk(m: number, phaseOffset = 0): ConstellationPoint[] {
  return Array.from({ length: m }, (_, k) => {
    const phi = (2 * Math.PI * k) / m + phaseOffset;
    return { i: Math.cos(phi), q: Math.sin(phi), symbol: k };
  });
}

function squareQam(m: number): ConstellationPoint[] {
  const side = Math.sqrt(m);
  const levels = Array.from({ length: side }, (_, k) => 2 * k - (side - 1));
  // Average energy of square M-QAM with levels ±1, ±3, ... is 2(M-1)/3.
  const norm = Math.sqrt((2 * (m - 1)) / 3);
  const points: ConstellationPoint[] = [];
  levels.forEach((q) =>
    levels.forEach((i) => points.push({ i: i / norm, q: q / norm, symbol: points.length })),
  );
  return points;
}

function pam(m: number): ConstellationPoint[] {
  const levels = Array.from({ length: m }, (_, k) => 2 * k - (m - 1));
  // Average energy of M-PAM with levels ±1, ±3, ... is (M^2-1)/3.
  const norm = Math.sqrt((m * m - 1) / 3);
  return levels.map((l, k) => ({ i: l / norm, q: 0, symbol: k }));
}

export function referenceConstellation(scheme: ReferenceScheme): ConstellationPoint[] {
  switch (scheme) {
    case "BPSK":
      return psk(2);
    case "QPSK":
      return psk(4, Math.PI / 4);
    case "8PSK":
      return psk(8);
    case "PAM4":
      return pam(4);
    case "QAM16":
      return squareQam(16);
    case "QAM64":
      return squareQam(64);
  }
}

export const schemeInfo: Record<ReferenceScheme, { bitsPerSymbol: number; family: string }> = {
  BPSK: { bitsPerSymbol: 1, family: "Phase-shift keying" },
  QPSK: { bitsPerSymbol: 2, family: "Phase-shift keying" },
  "8PSK": { bitsPerSymbol: 3, family: "Phase-shift keying" },
  PAM4: { bitsPerSymbol: 2, family: "Pulse-amplitude modulation" },
  QAM16: { bitsPerSymbol: 4, family: "Quadrature amplitude modulation" },
  QAM64: { bitsPerSymbol: 6, family: "Quadrature amplitude modulation" },
};
