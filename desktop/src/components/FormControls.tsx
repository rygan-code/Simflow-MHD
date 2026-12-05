import { useEffect, useRef, useState, type ChangeEvent, type ReactNode } from "react";

interface FieldProps {
  label: string;
  value: string | number | undefined;
  type?: "text" | "number";
  step?: string;
  disabled?: boolean;
  allowEmpty?: boolean;
  placeholder?: string;
  onChange: (value: string | number | undefined) => void;
  onBlur?: () => void;
}

function formatNumericProp(value: number | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? String(value) : "";
}

function NumericInput({
  value,
  step,
  integer,
  disabled,
  allowEmpty,
  placeholder,
  onChange,
  onBlur,
}: {
  value: number | undefined;
  step?: string;
  integer?: boolean;
  disabled?: boolean;
  allowEmpty?: boolean;
  placeholder?: string;
  onChange: (value: number | undefined) => void;
  onBlur?: () => void;
}) {
  const [draft, setDraft] = useState(() => formatNumericProp(value));
  const focusedRef = useRef(false);
  const prevPropRef = useRef(value);

  useEffect(() => {
    const propChanged = prevPropRef.current !== value;
    prevPropRef.current = value;
    if (!focusedRef.current) {
      setDraft(formatNumericProp(value));
    } else if (value === undefined && propChanged) {
      setDraft("");
    }
  }, [value]);

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    const raw = event.target.value;
    setDraft(raw);
    const trimmed = raw.trim();
    if (trimmed === "") {
      if (allowEmpty && prevPropRef.current !== undefined) {
        prevPropRef.current = undefined;
        onChange(undefined);
      }
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return;
    const emitted = integer || step === "1" ? Math.round(parsed) : parsed;
    prevPropRef.current = emitted;
    onChange(emitted);
  };

  const handleBlur = () => {
    focusedRef.current = false;
    const trimmed = draft.trim();
    if (trimmed === "" && allowEmpty) {
      setDraft("");
    } else {
      const parsed = Number(trimmed);
      if (trimmed === "" || !Number.isFinite(parsed)) {
        setDraft(formatNumericProp(value));
      } else {
        const normalized = integer || step === "1" ? Math.round(parsed) : parsed;
        if (value !== undefined && normalized !== value) {
          setDraft(formatNumericProp(value));
        } else {
          setDraft(String(normalized));
        }
      }
    }
    onBlur?.();
  };

  return (
    <input
      disabled={disabled}
      onBlur={handleBlur}
      onChange={handleChange}
      onFocus={() => {
        focusedRef.current = true;
      }}
      placeholder={placeholder}
      step={step ?? (integer ? "1" : "any")}
      type="number"
      value={draft}
    />
  );
}

export function Field({
  label,
  value,
  type = "text",
  step,
  disabled,
  allowEmpty,
  placeholder,
  onChange,
  onBlur,
}: FieldProps) {
  return (
    <label className="form-field">
      <span>{label}</span>
      {type === "number" ? (
        <NumericInput
          allowEmpty={allowEmpty}
          disabled={disabled}
          onBlur={onBlur}
          onChange={(next) => onChange(next)}
          placeholder={placeholder}
          step={step}
          value={
            typeof value === "number" && Number.isFinite(value)
              ? value
              : typeof value === "string" && value.trim() !== "" && Number.isFinite(Number(value))
                ? Number(value)
                : undefined
          }
        />
      ) : (
        <input
          disabled={disabled}
          onBlur={onBlur}
          onChange={(event) => onChange(event.target.value)}
          placeholder={placeholder}
          step={step}
          type={type}
          value={value ?? ""}
        />
      )}
    </label>
  );
}

interface SelectFieldProps {
  label: string;
  value: string;
  options: Array<[string, string]>;
  disabled?: boolean;
  onChange: (value: string) => void;
}

export function SelectField({ label, value, options, disabled, onChange }: SelectFieldProps) {
  const hasValue = options.some(([option]) => option === value);
  const displayOptions: Array<[string, string]> = hasValue
    ? options
    : [[value, `${value} (当前值)`], ...options];

  return (
    <label className="form-field">
      <span>{label}</span>
      <select disabled={disabled} onChange={(event) => onChange(event.target.value)} value={value}>
        {displayOptions.map(([option, text]) => (
          <option key={option} value={option}>
            {text}
          </option>
        ))}
      </select>
    </label>
  );
}

interface ToggleFieldProps {
  checked: boolean;
  label: string;
  detail?: string;
  disabled?: boolean;
  onChange: (value: boolean) => void;
}

export function ToggleField({ checked, label, detail, disabled, onChange }: ToggleFieldProps) {
  return (
    <label className="toggle-field">
      <input
        checked={checked}
        disabled={disabled}
        onChange={(event) => {
          if (!disabled) onChange(event.target.checked);
        }}
        type="checkbox"
      />
      <span className="toggle-track"><span /></span>
      <span>
        <strong>{label}</strong>
        {detail && <small>{detail}</small>}
      </span>
    </label>
  );
}

interface FieldGroupProps {
  title: string;
  caption?: string;
  children: ReactNode;
}

export function FieldGroup({ title, caption, children }: FieldGroupProps) {
  return (
    <section className="field-group">
      <header>
        <strong>{title}</strong>
        {caption && <small>{caption}</small>}
      </header>
      <div className="field-grid">{children}</div>
    </section>
  );
}

interface VectorFieldProps {
  label: string;
  value: number[];
  integer?: boolean;
  onChange: (value: number[]) => void;
}

export function VectorField({ label, value, integer, onChange }: VectorFieldProps) {
  const raw = Array.isArray(value) ? value : [];
  const values = [raw[0] ?? 0, raw[1] ?? 0, raw[2] ?? 0];
  return (
    <div className="vector-field">
      <span>{label}</span>
      <div>
        {values.map((item, index) => (
          <label key={index}>
            <small>{["X", "Y", "Z"][index]}</small>
            <NumericInput
              integer={integer}
              onChange={(parsed) => {
                if (parsed === undefined) return;
                const next = [...values];
                next[index] = parsed;
                onChange(next);
              }}
              step={integer ? "1" : "any"}
              value={item}
            />
          </label>
        ))}
      </div>
    </div>
  );
}
