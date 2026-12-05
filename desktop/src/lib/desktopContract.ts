import rawDesktopContract from "../../../config/desktop_contract.json";
import type { SolverModuleInfo } from "../types";

export interface DiagnosticsSubsectionContract {
  name: string;
  keys: string[];
}

export interface CaseTemplateDefaultsContract {
  initializer: string;
  modules: { enabled: string[] };
  backend: { mesh_type: "unstructured" | "structured"; device: string };
  mesh: {
    kind: string;
    cells: number[];
    lower: number[];
    upper: number[];
    boundaries: Record<string, string>;
  };
  output: { directory_prefix: string; write: boolean };
  time: { final_time: number; max_steps: number; output_interval: number };
}

export type MeshDefaultPair = Record<"structured" | "unstructured", Record<string, unknown> | null>;

export interface DesktopContract {
  schema_version: number;
  case_master_file: string;
  modules: SolverModuleInfo[];
  module_order: string[];
  module_dependencies: Record<string, string[]>;
  initializers: {
    structured_allowed: string[];
    unstructured_allowed: string[];
    mhd_only: string[];
    rmhd_1d: string[];
    rmhd_allowed: string[];
  };
  riemann_solvers: {
    structured_hydro: string[];
    structured_mhd: string[];
    unstructured_hydro: string[];
    unstructured_mhd: string[];
    rmhd: string[];
  };
  diagnostics_subsections: DiagnosticsSubsectionContract[];
  diagnostics_passive_params: string[];
  diagnostics_env_bool_keys: string[];
  diagnostics_env_file_keys: string[];
  diagnostics_env_to_param: Record<string, string>;
  em_env_bool_keys: string[];
  em_env_file_keys: string[];
  em_env_to_param: Record<string, string>;
  parameter_home_keys: {
    viscous_turbulence: string[];
    resistive_mhd: string[];
    implicit_solver: string[];
    flow_control_sources: string[];
    hydro: string[];
    electromagnetics: string[];
  };
  em_active_bool_params: string[];
  em_default_true_bool_params: string[];
  em_int_default_2_params: string[];
  rmhd_parameter_keys: string[];
  structured_default_parameters: Record<string, unknown>;
  case_template_defaults: CaseTemplateDefaultsContract;
  module_file_defaults: Record<string, MeshDefaultPair>;
  module_view_defaults: Record<string, MeshDefaultPair>;
}

export const DESKTOP_CONTRACT = rawDesktopContract as unknown as DesktopContract;

export const CASE_MASTER_FILE: string = DESKTOP_CONTRACT.case_master_file;
export const SOLVER_MODULE_CATALOG: readonly SolverModuleInfo[] = DESKTOP_CONTRACT.modules;
export const MODULE_ORDER: readonly string[] = DESKTOP_CONTRACT.module_order;
export const MODULE_DEPENDENCIES: Record<string, readonly string[]> = DESKTOP_CONTRACT.module_dependencies;

export const STRUCTURED_ALLOWED_INITIALIZERS = new Set<string>(DESKTOP_CONTRACT.initializers.structured_allowed);
export const UNSTRUCTURED_ALLOWED_INITIALIZERS = new Set<string>(DESKTOP_CONTRACT.initializers.unstructured_allowed);
export const MHD_ONLY_INITIALIZERS = new Set<string>(DESKTOP_CONTRACT.initializers.mhd_only);
export const RMHD_1D_INITIALIZERS = new Set<string>(DESKTOP_CONTRACT.initializers.rmhd_1d);
export const RMHD_ALLOWED_INITIALIZERS = new Set<string>(DESKTOP_CONTRACT.initializers.rmhd_allowed);

export const RIEMANN_SOLVERS = DESKTOP_CONTRACT.riemann_solvers;

export const DIAGNOSTICS_SUBSECTIONS: ReadonlyArray<readonly [string, readonly string[]]> =
  DESKTOP_CONTRACT.diagnostics_subsections.map((section) => [section.name, section.keys] as const);

export const DIAGNOSTICS_PASSIVE_PARAMS = new Set<string>(DESKTOP_CONTRACT.diagnostics_passive_params);
export const DIAGNOSTIC_ENV_BOOL_KEYS: readonly string[] = DESKTOP_CONTRACT.diagnostics_env_bool_keys;
export const DIAGNOSTIC_ENV_FILE_KEYS: readonly string[] = DESKTOP_CONTRACT.diagnostics_env_file_keys;
export const DIAGNOSTIC_ENV_TO_PARAM: Record<string, string> = DESKTOP_CONTRACT.diagnostics_env_to_param;

export const EM_ENV_BOOL_KEYS: readonly string[] = DESKTOP_CONTRACT.em_env_bool_keys;
export const EM_ENV_FILE_KEYS: readonly string[] = DESKTOP_CONTRACT.em_env_file_keys;
export const EM_ENV_TO_PARAM: Record<string, string> = DESKTOP_CONTRACT.em_env_to_param;

export const VISCOUS_PARAM_KEYS = new Set<string>(DESKTOP_CONTRACT.parameter_home_keys.viscous_turbulence);
export const RESISTIVE_PARAM_KEYS = new Set<string>(DESKTOP_CONTRACT.parameter_home_keys.resistive_mhd);
export const IMPLICIT_PARAM_KEYS = new Set<string>(DESKTOP_CONTRACT.parameter_home_keys.implicit_solver);
export const FLOW_CONTROL_PARAM_KEYS = new Set<string>(DESKTOP_CONTRACT.parameter_home_keys.flow_control_sources);
export const HYDRO_PARAM_KEYS = new Set<string>(DESKTOP_CONTRACT.parameter_home_keys.hydro);
export const EM_PARAM_KEYS = new Set<string>(DESKTOP_CONTRACT.parameter_home_keys.electromagnetics);

export const EM_ACTIVE_BOOL_PARAMS = new Set<string>(DESKTOP_CONTRACT.em_active_bool_params);
export const EM_DEFAULT_TRUE_BOOL_PARAMS = new Set<string>(DESKTOP_CONTRACT.em_default_true_bool_params);
export const EM_INT_DEFAULT_2_PARAMS = new Set<string>(DESKTOP_CONTRACT.em_int_default_2_params);
export const RMHD_PARAMETER_KEYS = new Set<string>(DESKTOP_CONTRACT.rmhd_parameter_keys);
export const STRUCTURED_DEFAULT_VALUES: Record<string, unknown> = DESKTOP_CONTRACT.structured_default_parameters;
export const CASE_TEMPLATE_DEFAULTS: CaseTemplateDefaultsContract = DESKTOP_CONTRACT.case_template_defaults;
export const MODULE_FILE_DEFAULTS: Record<string, MeshDefaultPair> = DESKTOP_CONTRACT.module_file_defaults;
export const MODULE_VIEW_DEFAULTS: Record<string, MeshDefaultPair> = DESKTOP_CONTRACT.module_view_defaults;
