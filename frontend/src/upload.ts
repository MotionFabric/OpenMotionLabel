const FORBIDDEN = /[<>:"/\\|?*\u0000-\u001f\u007f]/;
const RESERVED = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i;
const MAX_NAME = 64;

/** Why `value` can't be a subject or session folder name (the server's rules), or null. */
export function nameProblem(value: string, what: string): string | null {
  const name = value.normalize("NFC").trim();
  if (!name) return `Give the ${what}.`;
  if (name.length > MAX_NAME) return `The ${what} is longer than ${MAX_NAME} characters.`;
  if (name.startsWith(".")) return `The ${what} may not start with a dot.`;
  if (FORBIDDEN.test(name)) return `The ${what} may not contain < > : " / \\ | ? * or control characters.`;
  if (/[. ]$/.test(name)) return `The ${what} may not end with a dot or a space.`;
  if (RESERVED.test(name.split(".")[0].trim())) return `"${name}" is a reserved name on Windows.`;
  return null;
}

/** The subject and session of the folder being browsed, when it is `<subject>` or `<subject>/<session>`. */
export function sessionOf(path: string): { subject: string; session: string } {
  const parts = path.split("/").filter(Boolean);
  if (parts.length === 2) return { subject: parts[0], session: parts[1] };
  if (parts.length === 1) return { subject: parts[0], session: "" };
  return { subject: "", session: "" };
}

export function formatSize(bytes: number): string {
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  if (bytes >= 1e3) return `${Math.round(bytes / 1e3)} kB`;
  return `${bytes} B`;
}
