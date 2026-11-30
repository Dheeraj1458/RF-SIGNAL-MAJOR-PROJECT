export interface Stage {
  number: number;
  title: string;
  summary: string;
}

export const CURRENT_STAGE = 5;

export const roadmap: Stage[] = [
  {
    number: 1,
    title: "Project foundation",
    summary: "FastAPI + SQLite backend, React dashboard shell, routing and theming.",
  },
  {
    number: 2,
    title: "Data & signal processing",
    summary: "Dataset ingestion (RadioML), I/Q normalisation, FFT and spectrogram pipelines.",
  },
  {
    number: 3,
    title: "Model training & classification",
    summary: "CNN / LSTM classifiers in TensorFlow/Keras and the inference API.",
  },
  {
    number: 4,
    title: "Reliability & uncertainty",
    summary: "Calibration (ECE, reliability diagrams), entropy and MC-dropout uncertainty.",
  },
  {
    number: 5,
    title: "Integration, testing & reporting",
    summary: "Prediction history, demo API endpoints, exportable reports, security hardening, documentation.",
  },
];
