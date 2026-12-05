import { AlertCircle, CheckCircle2, LoaderCircle } from "lucide-react";

interface AppStatusProps {
  message: string;
  kind: "idle" | "busy" | "success" | "error";
}

export function AppStatus({ message, kind }: AppStatusProps) {
  const Icon = kind === "error" ? AlertCircle : kind === "success" ? CheckCircle2 : LoaderCircle;
  return (
    <footer className={`app-status ${kind}`}>
      <Icon className={kind === "busy" ? "spin" : ""} size={14} />
      <span>{message}</span>
    </footer>
  );
}
