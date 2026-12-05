import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { FADE, SPRING_MOMENTUM, useReducedMotionQuery } from '../lib/motion'

export interface LightboxImage {
  src: string
  title: string
  body: string
}

/**
 * Figures open in place: the picture grows out of the thumbnail that was
 * tapped and shrinks back into it on dismiss, so the click has an obvious
 * source and an obvious undo. Escape and a click outside both close.
 */
export function Lightbox({ image, onClose }: { image: LightboxImage | null; onClose: () => void }) {
  const reduced = useReducedMotionQuery()

  useEffect(() => {
    if (!image) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    // a dialog should not let the page scroll behind it
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = prev
    }
  }, [image, onClose])

  return (
    <AnimatePresence>
      {image && (
        <motion.div
          className="lightbox"
          role="dialog"
          aria-modal="true"
          aria-label={image.title}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={FADE}
          onPointerDown={(e) => e.target === e.currentTarget && onClose()}
        >
          <motion.figure
            className="lightbox__frame"
            layoutId={`figure:${image.src}`}
            transition={reduced ? FADE : SPRING_MOMENTUM}
            onPointerDown={(e) => e.stopPropagation()}
          >
            <img src={image.src} alt={image.title} />
            <figcaption>
              <b>{image.title}</b>
              <span>{image.body}</span>
            </figcaption>
          </motion.figure>
          <button className="lightbox__close icon-btn" onClick={onClose} aria-label="Close">
            <svg width="15" height="15" viewBox="0 0 16 16" aria-hidden>
              <path d="m4 4 8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
          </button>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

/** Opens the picture on click or Enter, and keeps the thumbnail as the origin. */
export function useLightbox() {
  const [image, setImage] = useState<LightboxImage | null>(null)
  return {
    image,
    open: (i: LightboxImage) => setImage(i),
    close: () => setImage(null),
  }
}
