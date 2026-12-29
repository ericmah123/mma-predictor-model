export interface FighterSearchResult {
  name: string;
  record: string;
  fights: number;
}

export interface FighterPrediction {
  name: string;
  prob: number;
  record: string;
}

export interface MethodProbabilities {
  KO?: number;
  Sub?: number;
  Dec?: number;
}

export interface ComparisonRow {
  stat: string;
  a: number | null;
  b: number | null;
  favors: "a" | "b" | null;
}

export interface PredictResponse {
  fighter_a: FighterPrediction;
  fighter_b: FighterPrediction;
  method: MethodProbabilities;
  comparison: ComparisonRow[];
  key_factors: KeyFactor[];
  caveats: string[];
}

export interface KeyFactor {
  factor: string;
  /** Change in fighter A's win probability; negative favours B. */
  impact: number;
}

export interface CalibrationBucket {
  from: number;
  to: number;
  fights: number;
  predicted: number;
  actual: number;
}

export interface Backtest {
  since: number;
  fights: number;
  accuracy: number;
  calibration: CalibrationBucket[];
}

export interface Meta {
  data_through: string;
  backtest: Backtest | null;
}

export interface JustifyResponse {
  summary: string;
  path_a: string;
  path_b: string;
}

export interface ApiError extends Error {
  status?: number;
}
