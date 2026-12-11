import { useState } from "react"
import { Eye, EyeOff } from "lucide-react"
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupInput,
} from "@/components/ui/input-group"

interface PasswordInputProps {
  id: string
  value: string
  onChange: (value: string) => void
  placeholder?: string
  disabled?: boolean
  "aria-invalid"?: boolean
}

export function PasswordInput({
  id,
  value,
  onChange,
  placeholder,
  disabled,
  "aria-invalid": ariaInvalid,
}: PasswordInputProps) {
  const [visible, setVisible] = useState(false)

  return (
    <InputGroup>
      <InputGroupInput
        id={id}
        type={visible ? "text" : "password"}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        autoComplete="off"
        disabled={disabled}
        aria-invalid={ariaInvalid}
        className="font-mono text-xs"
      />
      <InputGroupAddon align="inline-end">
        <InputGroupButton
          size="icon-xs"
          onClick={() => setVisible((prev) => !prev)}
          aria-label={visible ? "Hide API key" : "Show API key"}
          title={visible ? "Hide API key" : "Show API key"}
          disabled={disabled}
        >
          {visible ? <EyeOff strokeWidth={1.5} /> : <Eye strokeWidth={1.5} />}
        </InputGroupButton>
      </InputGroupAddon>
    </InputGroup>
  )
}
