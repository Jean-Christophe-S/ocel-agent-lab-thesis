import { type CSSProperties, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

interface InfoTooltipProps {
  id: string;
  label: string;
  text: string;
}

interface TooltipPosition {
  left: number;
  top: number;
  width: number;
  placement: "above" | "below";
}

const VIEWPORT_MARGIN = 16;
const TOOLTIP_GAP = 10;
const TOOLTIP_MAX_WIDTH = 340;
const ABOVE_SPACE_THRESHOLD = 150;

export function InfoTooltip({ id, label, text }: InfoTooltipProps) {
  const buttonRef = useRef<HTMLButtonElement>(null);
  const [visible, setVisible] = useState(false);
  const [position, setPosition] = useState<TooltipPosition | null>(null);

  useEffect(() => {
    if (!visible) {
      return;
    }

    function updatePosition() {
      // The tooltip is portaled to document.body, so positioning must be viewport
      // relative rather than constrained by dashboard panel overflow.
      const button = buttonRef.current;
      if (!button) {
        return;
      }

      const rect = button.getBoundingClientRect();
      const availableWidth = Math.max(180, window.innerWidth - VIEWPORT_MARGIN * 2);
      const width = Math.min(TOOLTIP_MAX_WIDTH, availableWidth);
      const maxLeft = Math.max(VIEWPORT_MARGIN, window.innerWidth - width - VIEWPORT_MARGIN);
      const left = clamp(
        rect.left + rect.width / 2 - width / 2,
        VIEWPORT_MARGIN,
        maxLeft
      );
      const placement = rect.top > ABOVE_SPACE_THRESHOLD ? "above" : "below";
      const top =
        placement === "above"
          ? Math.max(VIEWPORT_MARGIN, rect.top - TOOLTIP_GAP)
          : Math.min(window.innerHeight - VIEWPORT_MARGIN, rect.bottom + TOOLTIP_GAP);

      setPosition({ left, placement, top, width });
    }

    updatePosition();
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);

    return () => {
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [visible]);

  const tooltipStyle: CSSProperties | undefined = position
    ? {
        left: position.left,
        top: position.top,
        width: position.width,
      }
    : undefined;

  return (
    <span className="tooltip-anchor">
      <button
        aria-describedby={visible ? id : undefined}
        aria-label={label}
        className="info-icon-button"
        onBlur={() => setVisible(false)}
        onClick={(event) => event.stopPropagation()}
        onFocus={() => setVisible(true)}
        onMouseEnter={() => setVisible(true)}
        onMouseLeave={() => setVisible(false)}
        ref={buttonRef}
        type="button"
      >
        i
      </button>
      {visible && position && typeof document !== "undefined"
        ? createPortal(
            <span
              className="info-tooltip"
              data-placement={position.placement}
              id={id}
              role="tooltip"
              style={tooltipStyle}
            >
              {text}
            </span>,
            document.body
          )
        : null}
    </span>
  );
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}
