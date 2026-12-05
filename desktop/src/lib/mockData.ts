import type { CaseBundle, CaseFile, EnvironmentStatus, ResultFile } from "../types";
import { createCaseBundleTemplate } from "./caseConfig";

const now = Math.floor(Date.now() / 1000);

export const mockEnvironment: EnvironmentStatus = {
  workspace: "/path/to/Simflow",
  julia: "julia version 1.13.3",
  mpi: "Microsoft MPI 10.1",
  cuda: "NVIDIA GeForce RTX 2060 SUPER, 591.74",
  paraview: "ParaView 5.13",
};

export const mockCases: CaseFile[] = [
  "unstructured_smoke",
  "unstructured_sod",
  "unstructured_resistive_ct",
  "hartmann_ct",
].map((name, index) => ({
  name,
  fileName: name,
  relativePath: `config/cases/${name}`,
  modified: now - index * 840,
}));

export const mockBundles = new Map<string, CaseBundle>(
  mockCases.map((caseFile) => [caseFile.fileName, createCaseBundleTemplate(caseFile.name)]),
);

export const mockResults: ResultFile[] = [
  {
    name: "state-000690.vtu",
    relativePath: "PLT/unstructured_sod/state-000690.vtu",
    kind: "PLT",
    extension: "vtu",
    size: 2_841_440,
    modified: now - 120,
  },
  {
    name: "plt-1000.xmf",
    relativePath: "PLT/plt-1000.xmf",
    kind: "PLT",
    extension: "xmf",
    size: 8_240,
    modified: now - 400,
  },
  {
    name: "chk-1000-b0.h5",
    relativePath: "CHK/chk-1000-b0.h5",
    kind: "CHK",
    extension: "h5",
    size: 18_412_000,
    modified: now - 420,
  },
];
