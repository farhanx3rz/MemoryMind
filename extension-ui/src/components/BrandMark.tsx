interface BrandMarkProps {
  className?: string
}

export function BrandMark({ className = "size-5 text-primary" }: BrandMarkProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M9.5 4.5a3.5 3.5 0 0 0-3.3 2.3A3.5 3.5 0 0 0 4 10a3.5 3.5 0 0 0 1 2.4A3.5 3.5 0 0 0 6.5 18a3.5 3.5 0 0 0 3 1.5h1.2l1.3 2 1.3-2h1.2a3.5 3.5 0 0 0 3-1.5 3.5 3.5 0 0 0 1.5-5.6A3.5 3.5 0 0 0 20 10a3.5 3.5 0 0 0-2.2-3.2A3.5 3.5 0 0 0 14.5 4.5a3 3 0 0 0-5 0Z" />
      <path d="M8.5 12c0-1.1.9-2 2-2 .9 0 1.5.5 2 1.3.5-.8 1.1-1.3 2-1.3 1.1 0 2 .9 2 2s-.9 2-2 2c-.9 0-1.5-.5-2-1.3-.5.8-1.1 1.3-2 1.3-1.1 0-2-.9-2-2Z" />
    </svg>
  )
}
