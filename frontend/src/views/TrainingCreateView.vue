<template>
  <AppShell>
    <h1 class="page-title">创建训练任务</h1>
    <section class="card">
      <el-form label-position="top">
        <div class="grid grid-3">
          <el-form-item label="数据集">
            <el-select v-model="selectedDatasetId" placeholder="选择数据集" @change="loadVersions">
              <el-option v-for="dataset in datasets" :key="dataset.id" :label="dataset.name" :value="dataset.id" />
            </el-select>
          </el-form-item>
          <el-form-item label="数据集版本">
            <el-select v-model="form.dataset_version_id" placeholder="选择已导出的版本" @change="syncVersionTask">
              <el-option
                v-for="version in versions"
                :key="version.id"
                :label="`${version.name} #${version.id} (${version.export_format})`"
                :value="version.id"
              />
            </el-select>
          </el-form-item>
          <el-form-item label="任务类型">
            <el-select v-model="form.task_type" @change="onTaskTypeChange">
              <el-option label="目标检测" value="detection" />
              <el-option label="语义分割 (U-Net)" value="segmentation" />
              <el-option label="实例分割 (YOLO)" value="instance_segmentation" />
              <el-option label="图像分类" value="classification" />
              <el-option label="姿态估计" value="pose" />
              <el-option label="旋转框检测" value="obb" />
            </el-select>
          </el-form-item>
        </div>

        <el-alert
          v-if="runtimeInfo"
          :title="`运行环境：Ultralytics ${runtimeInfo.ultralytics_version || '-'}，Torch ${runtimeInfo.torch_version || '-'}，CUDA ${runtimeInfo.cuda_available ? '可用' : '不可用'}`"
          type="info"
          show-icon
          :closable="false"
          style="margin-bottom: 16px"
        />
        <el-alert
          v-if="selectedDatasetId && !versions.length"
          title="当前数据集还没有可训练的数据集版本。请先在数据集管理页完成标注，并生成对应格式的数据集版本。"
          type="warning"
          show-icon
          :closable="false"
          style="margin-bottom: 16px"
        />
        <el-alert
          v-else-if="form.dataset_version_id && !form.model_name"
          title="当前数据集版本没有匹配的训练模型，请检查任务类型和导出格式是否一致。"
          type="warning"
          show-icon
          :closable="false"
          style="margin-bottom: 16px"
        />

        <el-form-item label="模型">
          <el-select v-model="form.model_name" @change="syncModelConfig">
            <el-option v-for="spec in taskModelSpecs" :key="spec.model_name" :label="spec.model_name" :value="spec.model_name" />
          </el-select>
        </el-form-item>

        <div class="grid grid-3">
          <el-form-item v-for="param in paramEntries" :key="param.name" :label="paramLabel(param.name)">
            <el-select v-if="paramChoices(param.name, param.spec).length" v-model="form.config[param.name]">
              <el-option
                v-for="choice in paramChoices(param.name, param.spec)"
                :key="String(choice)"
                :label="deviceLabel(param.name, choice)"
                :value="choice"
              />
            </el-select>
            <el-input-number
              v-else-if="param.spec.type === 'int' || param.spec.type === 'float'"
              v-model="form.config[param.name]"
              :min="param.spec.min ?? undefined"
              :max="param.spec.max ?? undefined"
              :step="paramStep(param.name, param.spec.type)"
              :precision="param.spec.type === 'int' ? 0 : 6"
              controls-position="right"
            />
            <el-switch v-else-if="param.spec.type === 'boolean'" v-model="form.config[param.name]" />
            <el-input v-else v-model="form.config[param.name]" />
          </el-form-item>
        </div>

        <el-alert
          v-if="currentVersion?.class_map?.classes?.length"
          :title="`本版本实际类别数：${currentVersion.class_count}；${classMapText(currentVersion.class_map)}`"
          type="success"
          show-icon
          :closable="false"
          style="margin-bottom: 16px"
        />

        <MetricSelector v-model="form.selected_metrics" :metrics="availableMetrics" />
        <el-alert
          v-if="currentSpec?.model_name === 'unet'"
          title="U-Net 使用 U-Net 掩码数据集版本，训练数据目录需要包含 images/train、images/val、masks/train、masks/val。"
          type="info"
          show-icon
          :closable="false"
          style="margin-top: 16px"
        />
        <el-button
          type="primary"
          style="margin-top: 16px"
          :disabled="!form.dataset_version_id || !form.model_name"
          @click="createJob"
        >
          创建训练任务
        </el-button>
      </el-form>
    </section>
  </AppShell>
</template>

<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'
import MetricSelector from '../components/MetricSelector.vue'
import { visibleDatasets } from '../utils/datasets'

type DatasetRow = {
  id: number
  name: string
  task_type?: string
}

type DatasetVersionRow = {
  id: number
  name: string
  dataset_id: number
  task_type: string
  export_format: string
  class_count?: number
  class_map?: {
    classes?: Array<{ class_id: number; label_name: string }>
  }
}

type ParamSpec = {
  type: string
  min?: number | null
  max?: number | null
  choices?: Array<string | number | boolean> | null
  default?: string | number | boolean | null
}

type ModelSpec = {
  task_type: string
  model_name: string
  task_family?: string
  weight_name?: string
  export_formats?: string[]
  default_metrics?: string[]
  supported_metrics: string[]
  supported_params: Record<string, ParamSpec>
}

type RuntimeInfo = {
  ultralytics_version?: string
  torch_version?: string
  cuda_available: boolean
  cuda_device_count?: number
  devices: string[]
}

type TrainingForm = {
  dataset_version_id?: number
  task_type: string
  model_name: string
  config: Record<string, any>
  selected_metrics: string[]
}

const PARAM_LABELS: Record<string, string> = {
  epochs: 'Epochs',
  batch_size: 'Batch Size',
  image_size: 'Image Size',
  learning_rate: 'Learning Rate',
  weight_decay: 'Weight Decay',
  lrf: 'Final LR Factor',
  patience: 'Early Stop Patience',
  workers: 'Workers',
  cache: 'Cache Dataset',
  amp: 'AMP',
  pretrained: 'Pretrained',
  seed: 'Seed',
  optimizer: 'Optimizer',
  base_channels: 'Base Channels',
  num_workers: 'DataLoader Workers',
  device: 'Device',
  augmentations: 'Augmentations',
}

const route = useRoute()
const router = useRouter()
const datasets = ref<DatasetRow[]>([])
const versions = ref<DatasetVersionRow[]>([])
const specs = ref<ModelSpec[]>([])
const runtimeInfo = ref<RuntimeInfo | null>(null)
const selectedDatasetId = ref<number>()
const queryVersionId = Number(route.query.dataset_version_id || 0)
const sourceJobId = Number(route.query.from_job_id || 0)
const form = reactive<TrainingForm>({
  dataset_version_id: queryVersionId || undefined,
  task_type: 'detection',
  model_name: '',
  config: {},
  selected_metrics: [],
})

const taskModelSpecs = computed(() => specs.value.filter((spec) => spec.task_type === form.task_type))
const currentSpec = computed(() => specs.value.find((spec) => spec.model_name === form.model_name && spec.task_type === form.task_type))
const currentVersion = computed(() => versions.value.find((item) => item.id === form.dataset_version_id))
const availableMetrics = computed(() => currentSpec.value?.supported_metrics ?? [])
const paramEntries = computed(() =>
  Object.entries(currentSpec.value?.supported_params ?? {}).map(([name, spec]) => ({ name, spec })),
)

function paramLabel(name: string) {
  return PARAM_LABELS[name] ?? name
}

function paramStep(name: string, type: string) {
  if (type === 'int') return 1
  if (name === 'learning_rate' || name === 'weight_decay' || name === 'lrf') return 0.0001
  return 0.01
}

function runtimeDevices() {
  const devices = runtimeInfo.value?.devices?.length ? runtimeInfo.value.devices : ['cpu']
  return devices.map(String)
}

function defaultDevice() {
  const devices = runtimeDevices()
  if (runtimeInfo.value?.cuda_available) {
    return devices.find((device) => device !== 'cpu') ?? '0'
  }
  return 'cpu'
}

function paramChoices(name: string, spec: ParamSpec) {
  if (name === 'device') {
    return runtimeDevices()
  }
  return spec.choices ?? []
}

function deviceLabel(name: string, choice: string | number | boolean) {
  if (name !== 'device') return String(choice)
  if (String(choice) === 'cpu') return 'cpu'
  return `${choice} (CUDA)`
}

function classMapText(classMap?: DatasetVersionRow['class_map']) {
  const classes = classMap?.classes ?? []
  return classes.map((item) => `${item.class_id}: ${item.label_name}`).join('，')
}

function defaultConfig(spec: ModelSpec) {
  const config: Record<string, any> = {}
  for (const [name, param] of Object.entries(spec.supported_params)) {
    if (name === 'device') {
      config[name] = defaultDevice()
    } else if (param.default !== null && param.default !== undefined) {
      config[name] = param.default
    } else if (param.choices?.length) {
      config[name] = param.choices[0]
    } else if (param.type === 'int' || param.type === 'float') {
      config[name] = param.min ?? 0
    } else {
      config[name] = ''
    }
  }
  return config
}

function sanitizeConfigForSpec(source: Record<string, any> = {}, spec = currentSpec.value) {
  if (!spec) return {}
  const config = defaultConfig(spec)
  for (const [key, value] of Object.entries(source || {})) {
    if (Object.prototype.hasOwnProperty.call(spec.supported_params, key)) {
      config[key] = value
    }
  }
  return config
}

function syncMetrics() {
  form.selected_metrics = form.selected_metrics.filter((metric) => availableMetrics.value.includes(metric))
  if (!form.selected_metrics.length && currentSpec.value) {
    form.selected_metrics = currentSpec.value.default_metrics?.length
      ? [...currentSpec.value.default_metrics]
      : availableMetrics.value.slice(0, 5)
  }
}

function syncModelConfig() {
  if (!currentSpec.value) return
  form.config = sanitizeConfigForSpec(form.config, currentSpec.value)
  syncMetrics()
}

function ensureModelForTask() {
  if (!taskModelSpecs.value.length) {
    form.model_name = ''
    form.config = {}
    form.selected_metrics = []
    return
  }
  if (!taskModelSpecs.value.some((spec) => spec.model_name === form.model_name)) {
    form.model_name = taskModelSpecs.value[0].model_name
  }
  syncModelConfig()
}

function onTaskTypeChange() {
  ensureModelForTask()
}

function syncVersionTask() {
  const version = versions.value.find((item) => item.id === form.dataset_version_id)
  if (!version) return
  form.task_type = version.task_type
  ensureModelForTask()
}

async function loadVersions() {
  if (!selectedDatasetId.value) {
    versions.value = []
    return
  }
  const { data } = await http.get<DatasetVersionRow[]>(`/datasets/${selectedDatasetId.value}/versions`)
  versions.value = data
  if (!form.dataset_version_id && data.length) {
    form.dataset_version_id = data[0].id
  }
  syncVersionTask()
}

async function createJob() {
  try {
    if (!currentSpec.value) {
      ElMessage.error('请选择可用模型')
      return
    }
    const payload = {
      dataset_version_id: form.dataset_version_id,
      task_type: form.task_type,
      model_name: form.model_name,
      config: sanitizeConfigForSpec(form.config, currentSpec.value),
      selected_metrics: [...form.selected_metrics],
    }
    const { data } = await http.post('/training/jobs', payload)
    await router.push(`/training/${data.id}/monitor`)
  } catch (error) {
    const responseError = error as { response?: { data?: { detail?: string } }; message?: string }
    ElMessage.error(responseError.response?.data?.detail || responseError.message || '创建训练任务失败')
  }
}

async function applySourceJob(jobId: number) {
  const { data: job } = await http.get<Record<string, any>>(`/training/jobs/${jobId}`)
  const { data: version } = await http.get<DatasetVersionRow>(`/dataset-versions/${job.dataset_version_id}`)
  selectedDatasetId.value = version.dataset_id
  form.dataset_version_id = version.id
  form.task_type = job.task_type
  await loadVersions()
  form.model_name = job.model_name
  ensureModelForTask()
  if (!currentSpec.value) {
    ElMessage.warning(`任务 ${jobId} 的模型当前不可用，请重新选择模型`)
    return
  }
  form.config = sanitizeConfigForSpec(job.config || {}, currentSpec.value)
  if (form.config.device && !runtimeDevices().includes(String(form.config.device))) {
    form.config.device = defaultDevice()
  }
  form.selected_metrics = Array.isArray(job.selected_metrics) ? [...job.selected_metrics] : []
  syncMetrics()
  ElMessage.success(`已载入任务 ${jobId} 的参数，可调整后重新创建训练任务`)
}

onMounted(async () => {
  const [datasetsRes, specsRes, runtimeRes] = await Promise.all([
    http.get<DatasetRow[]>('/datasets'),
    http.get<ModelSpec[]>('/training/model-specs'),
    http.get<RuntimeInfo>('/system/runtime'),
  ])
  datasets.value = visibleDatasets(datasetsRes.data)
  specs.value = specsRes.data
  runtimeInfo.value = runtimeRes.data

  if (sourceJobId) {
    await applySourceJob(sourceJobId)
    return
  }

  if (queryVersionId) {
    const { data } = await http.get<DatasetVersionRow>(`/dataset-versions/${queryVersionId}`)
    if (!datasets.value.some((dataset) => dataset.id === data.dataset_id)) {
      ElMessage.warning('该数据集已在当前界面隐藏，请选择其他可见数据集训练。')
      selectedDatasetId.value = datasets.value[0]?.id
      ensureModelForTask()
      await loadVersions()
      return
    }
    selectedDatasetId.value = data.dataset_id
    form.dataset_version_id = data.id
    form.task_type = data.task_type
  } else if (datasets.value.length) {
    selectedDatasetId.value = datasets.value[0].id
  }
  ensureModelForTask()
  await loadVersions()
})
</script>
