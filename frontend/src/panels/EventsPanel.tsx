import { eventsByTime, FOOT_OFF, FOOT_STRIKE } from "../data";
import { useStore } from "../store";

const ADD: [string, string, string][] = [
  ["Left", FOOT_STRIKE, "Left strike"],
  ["Left", FOOT_OFF, "Left off"],
  ["Right", FOOT_STRIKE, "Right strike"],
  ["Right", FOOT_OFF, "Right off"],
];

/** Detect foot strikes and foot offs, and add, move or delete events by hand. */
export function EventsPanel() {
  const trial = useStore((s) => s.trial);
  const frame = useStore((s) => s.frame);
  const editing = useStore((s) => s.editing);
  const selected = useStore((s) => s.selectedEvent);
  const report = useStore((s) => s.eventReport);
  const threshold = useStore((s) => s.eventThreshold);
  const plates = useStore((s) => s.plates);
  const detect = useStore((s) => s.detectEvents);
  const add = useStore((s) => s.addEvent);
  const move = useStore((s) => s.moveEvent);
  const remove = useStore((s) => s.deleteEvent);
  const select = useStore((s) => s.selectEvent);
  const setThreshold = useStore((s) => s.setEventThreshold);
  const dismiss = useStore((s) => s.dismissEventReport);
  const setFrame = useStore((s) => s.setFrame);
  if (!trial) return <p className="hint">Open a trial.</p>;
  const first = trial.meta.first_frame;
  const ordered = eventsByTime(trial.meta.events);
  return (
    <div className="events-panel">
      <section className="gap-tools">
        <div className="tool-row">
          <button
            className="primary"
            onClick={() => void detect()}
            disabled={editing}
            title="Foot strikes and foot offs from clean force-plate contacts, and from the heel, toe and pelvis markers for the other steps. They replace the trial's foot strikes and foot offs; other events stay. Ctrl/⌘ Z undoes it."
          >
            Detect events
          </button>
          {plates && (
            <>
              <span>plate threshold</span>
              <input
                type="number"
                min={1}
                step={5}
                value={threshold}
                onChange={(event) => setThreshold(Math.max(1, Number(event.target.value) || 1))}
                aria-label="Force above which a foot is on a plate (N)"
              />
              <span>N</span>
            </>
          )}
        </div>
        {report && (
          <div className="fill-report" role="status">
            <div>
              <strong>
                {report.plate + report.markers} {report.plate + report.markers === 1 ? "event" : "events"}
              </strong>
              <span className="muted">
                {" "}
                ({report.plate} from force plates, {report.markers} from the markers
                {report.kept ? `; ${report.kept} other ${report.kept === 1 ? "event" : "events"} kept` : ""})
              </span>
              <button className="close" onClick={dismiss} aria-label="Close">
                ×
              </button>
            </div>
            {report.contacts.map((c, k) => (
              <div key={k} className={c.clean ? "muted" : "warn-text"}>
                Plate {c.plate + 1}: {c.side ?? "no foot"}
                {c.start !== null ? `, frames ${Math.round(c.start) + first}–${Math.round(c.stop ?? c.start) + first}` : ""}
                {c.clean ? " (used)" : ` — not used: ${c.reason}`}
              </div>
            ))}
            {report.warnings.map((w) => (
              <div key={w} className="warn-text">
                {w}
              </div>
            ))}
          </div>
        )}
      </section>
      <section className="gap-tools">
        <div className="tool-row">
          <span>Add at frame {frame + first}:</span>
        </div>
        <div className="tool-row">
          {ADD.map(([context, label, title]) => (
            <button
              key={title}
              className={`event-add ${context.toLowerCase()}`}
              onClick={() => void add(label, context)}
              disabled={editing}
              title={`Add a ${context.toLowerCase()} ${label.toLowerCase()} at this frame`}
            >
              {title}
            </button>
          ))}
        </div>
      </section>
      <section className="event-list">
        {ordered.length === 0 ? (
          <p className="hint">No events. Detect them, or add them at the current frame.</p>
        ) : (
          ordered.map(({ event, i }) => (
            <div key={i} className={`event-item ${event.context.toLowerCase()} ${selected === i ? "selected" : ""}`}>
              <button
                className="event-main"
                onClick={() => {
                  select(i);
                  setFrame(event.index);
                }}
                title="Go to this event (drag it on the timeline to move it)"
              >
                <span>
                  {event.context} {event.label}
                </span>
                <span className="muted">frame {event.frame}</span>
              </button>
              <button
                onClick={() => void move(i, frame)}
                disabled={editing || event.index === frame}
                title={`Move it to frame ${frame + first}`}
              >
                Move here
              </button>
              <button className="marker-clear" onClick={() => void remove(i)} disabled={editing} aria-label="Delete event">
                ×
              </button>
            </div>
          ))
        )}
      </section>
    </div>
  );
}
