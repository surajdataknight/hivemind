import { useEffect, useMemo, useState, type FormEvent } from "react";
import { signIn, signInOptions, type Session, type SignInOption } from "./api";
import { Door } from "./Door";
import { signInGroups } from "./signInGroups";

// a fake sign-in: the simulated business hands out a session for any of its made-up customers, no password
export function SignIn({ onSignedIn }: { onSignedIn: (session: Session) => void }) {
  const [options, setOptions] = useState<SignInOption[] | null>(null);
  const [typed, setTyped] = useState("");
  const [unreachable, setUnreachable] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [working, setWorking] = useState(false);
  const groups = useMemo(() => signInGroups(options ?? []), [options]);

  useEffect(() => {
    signInOptions()
      .then(setOptions)
      .catch(() => {
        setOptions([]);
        setUnreachable(true);
      });
  }, []);

  const enter = async (customerId: string) => {
    setWorking(true);
    setError(null);
    try {
      onSignedIn(await signIn(customerId));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Sign-in failed.");
      setWorking(false);
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const id = typed.trim().toUpperCase();
    if (id) void enter(id);
  };

  return (
    <Door
      room="shop"
      title="HiveMart support"
      note="Demo sign-in. Every customer here is made up and no password is asked."
      ask="Who needs help?"
      say={
        unreachable ? (
          <p className="error" role="alert">
            Couldn&apos;t reach the HiveMart backend. Is it running?
          </p>
        ) : (
          <p>{options === null ? "Loading customers…" : "Pick a customer, or type an id, to open their support chat."}</p>
        )
      }
      groups={groups}
      busy={working}
      onPick={(id) => void enter(id)}
    >
      <form onSubmit={submit} className="by-id">
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <label htmlFor="customer-id">Type a customer id</label>
        <div className="box">
          <input
            id="customer-id"
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
            placeholder="CUST-00042"
            autoComplete="off"
          />
          <button type="submit" className="send" disabled={working || !typed.trim()}>
            Sign in
          </button>
        </div>
      </form>
    </Door>
  );
}
