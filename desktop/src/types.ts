export type WorkspaceView = "case" | "run" | "results" | "capabilities";
export type CaseSection = "setup" | "modules" | "diagnostics" | "mesh" | "physics" | "numerics" | "source";

export interface SolverModuleInfo {
  id: string;
  category: string;
  display_name: string;
  summary: string;
  depends_on: string[];
  conflicts_with: string[];
  supported_topologies: string[];
  supported_backends: string[];
  compile_flags?: string[];
  workspace_key: string;
  config_sections: string[];
  control_file?: string;
}

export interface CaseFile {
  name: string;
  fileName: string;
  relativePath: string;
  modified: number;
}

export interface CaseBundle {
  files: Record<string, string>;
}

export interface FileFieldEdit {
  file: string;
  path?: string[];
  value?: unknown;
  ensureContent?: string;
}

export interface ResultFile {
  name: string;
  relativePath: string;
  kind: string;
  extension: string;
  size: number;
  modified: number;
}

export interface EnvironmentStatus {
  workspace: string;
  julia: string | null;
  mpi: string | null;
  cuda: string | null;
  paraview: string | null;
}

export interface CommandResult {
  ok: boolean;
  stdout: string;
  stderr: string;
  exitCode: number | null;
}

export interface RunSnapshot {
  running: boolean;
  stopping?: boolean;
  runId?: number | null;
  pid: number | null;
  caseName: string | null;
  startedAt: number | null;
  exitCode: number | null;
}

export interface RunOutputEvent {
  runId?: number;
  stream: "stdout" | "stderr";
  line: string;
  timestamp: number;
}

export interface ProgressPoint {
  step: number;
  time: number;
  dt: number | null;
}

export interface CaseDocument {
  name?: string;
  initializer?: string;
  modules?: {
    enabled?: string[];
    [key: string]: boolean | string[] | undefined;
  };
  backend?: {
    mesh_type?: string;
    device?: string;
  };
  mesh?: {
    kind?: string;
    path?: string;
    cells?: number[];
    lower?: number[];
    upper?: number[];
    boundaries?: Record<string, string>;
  };
  physics?: {
    equations?: string;
    gamma?: number;
    gas_constant?: number;
    prandtl?: number;
    wall_temperature?: number;
    sutherland_constant?: number;
    sutherland_temperature?: number;
    viscous?: boolean;
    resistive?: boolean;
    resistivity?: number;
    ct?: boolean;
  };
  numerics?: {
    order?: number;
    riemann?: string;
    cfl?: number;
    density_floor?: number;
    pressure_floor?: number;
  };
  time?: {
    final_time?: number;
    max_steps?: number;
    output_interval?: number;
  };
  parallel?: {
    enabled?: boolean;
    partitioner?: string;
    compute_imbalance?: number;
    memory_imbalance?: number;
    max_ghost_ratio?: number;
    periodic_edge_multiplier?: number;
    seed?: number;
    gpu_aware?: boolean;
  };
  output?: {
    directory?: string;
    write?: boolean;
  };
  checkpoint?: {
    enabled?: boolean;
    interval?: number;
    directory?: string;
    keep?: number;
    restart?: string;
  };
  structured?: {
    precision?: string;
    ghost_width?: number;
    periodic?: boolean[];
    block_grid?: number[];
    rank_layout?: number[][];
    parameters?: Record<string, boolean | number | string | number[] | boolean[]>;
    extensions?: string[];
  };
  environment?: Record<string, string>;
  [key: string]: unknown;
}
