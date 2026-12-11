import { Card, CardContent } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"

export function LoadingView() {
  return (
    <div className="flex flex-col gap-3 p-3.5">
      <div className="flex items-center justify-between pb-1">
        <div className="flex items-center gap-2">
          <Skeleton className="size-5 rounded-md" />
          <Skeleton className="h-4 w-28" />
        </div>
        <div className="flex items-center gap-1.5">
          <Skeleton className="size-7 rounded-md" />
          <Skeleton className="size-7 rounded-md" />
        </div>
      </div>

      <Card className="rounded-xl py-0 shadow-sm">
        <CardContent className="flex flex-col gap-2.5 p-3">
          <Skeleton className="h-3.5 w-24" />
          <Skeleton className="h-16 w-full rounded-lg" />
          <div className="flex items-center justify-between">
            <Skeleton className="h-4 w-24" />
            <Skeleton className="h-8 w-16 rounded-lg" />
          </div>
        </CardContent>
      </Card>

      <div className="grid grid-cols-2 gap-2">
        <Skeleton className="h-8 rounded-lg" />
        <Skeleton className="h-8 rounded-lg" />
      </div>

      <Skeleton className="h-10 w-full rounded-xl" />
    </div>
  )
}
