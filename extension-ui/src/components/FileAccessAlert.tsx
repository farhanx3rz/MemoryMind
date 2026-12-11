import { AlertCircle } from "lucide-react"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { openExtensionSettings } from "@/lib/chrome-helpers"

interface FileAccessAlertProps {
  onSelectManualPdf?: () => void
  compact?: boolean
}

export function FileAccessAlert({
  onSelectManualPdf,
  compact = false,
}: FileAccessAlertProps) {
  return (
    <Alert variant="destructive">
      <AlertCircle strokeWidth={1.5} />
      <AlertTitle>Local PDF access restricted</AlertTitle>
      <AlertDescription className="flex flex-col gap-2">
        <p className="text-xs leading-relaxed">
          {compact
            ? "Enable 'Allow access to file URLs' in extension settings or upload the PDF manually."
            : "Chrome blocks extensions from reading local file:// URLs by default. Enable 'Allow access to file URLs' or pick the PDF file directly."}
        </p>
        <div className="flex flex-wrap gap-2">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={openExtensionSettings}
          >
            Open extension settings
          </Button>
          {onSelectManualPdf && (
            <Button
              type="button"
              variant="default"
              size="sm"
              onClick={onSelectManualPdf}
            >
              Select PDF manually
            </Button>
          )}
        </div>
      </AlertDescription>
    </Alert>
  )
}
