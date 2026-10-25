export type DatasetLike = {
  id?: number
  name?: string
  task_type?: string
}

const HIDDEN_DEMO_DATASET_NAMES = new Set(['kvasir-seg'])

export function isHiddenDataset(dataset: DatasetLike | null | undefined) {
  if (!dataset?.name) return false
  return HIDDEN_DEMO_DATASET_NAMES.has(dataset.name.trim().toLowerCase())
}

export function visibleDatasets<T extends DatasetLike>(datasets: T[]) {
  return datasets.filter((dataset) => !isHiddenDataset(dataset))
}
