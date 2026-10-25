<template>
  <AppShell>
    <h1 class="page-title">模型推理</h1>

    <section class="card inference-panel">
      <el-alert
        v-if="!availableModels.length"
        title="暂无可推理模型。训练完成或中断后登记了 best.pt 的模型会显示在这里。"
        type="info"
        show-icon
        :closable="false"
      />

      <el-form v-else label-position="top" class="inference-form">
        <el-form-item label="模型">
          <el-select v-model="selectedModelId" filterable placeholder="选择已训练模型">
            <el-option
              v-for="model in availableModels"
              :key="model.id"
              :label="`${model.name} · ${model.model_name} · ${taskName(model.task_type)}`"
              :value="model.id"
            />
          </el-select>
        </el-form-item>

        <el-form-item label="图片">
          <div class="file-picker">
            <input type="file" accept="image/*" @change="handleFileChange" />
            <span class="muted">{{ selectedFile ? selectedFile.name : '未选择图片' }}</span>
          </div>
        </el-form-item>

        <el-form-item label="设备">
          <el-select v-model="form.device">
            <el-option label="自动" value="auto" />
            <el-option v-for="device in runtimeDevices" :key="device" :label="deviceLabel(device)" :value="device" />
          </el-select>
        </el-form-item>

        <el-form-item label="置信度">
          <el-slider v-model="form.confidence" :min="0.05" :max="0.95" :step="0.05" show-input />
        </el-form-item>

        <el-form-item label="推理尺寸">
          <el-select v-model="form.imageSize">
            <el-option v-for="size in imageSizeOptions" :key="size" :label="`${size}`" :value="size" />
          </el-select>
        </el-form-item>

        <el-button type="primary" :loading="running" :disabled="!canRun" @click="runInference">运行推理</el-button>
      </el-form>
    </section>

    <section v-if="previewUrl || result" class="inference-grid">
      <div class="card">
        <h2>输入图片</h2>
        <div class="inference-preview">
          <img v-if="previewUrl" :src="previewUrl" alt="输入图片" />
          <span v-else class="muted">未选择图片</span>
        </div>
      </div>

      <div class="card">
        <h2>推理结果</h2>
        <div class="inference-preview" :class="{ 'classification-result-preview': result?.output_type === 'classification' }">
          <div v-if="topClassificationPrediction" class="classification-result-card">
            <div class="result-kicker">最高概率类别</div>
            <div class="result-label">{{ topClassificationPrediction.label }}</div>
            <div class="result-confidence">{{ formatPercent(topClassificationPrediction.confidence) }}</div>
            <div class="muted">模型：{{ result?.model_name }}</div>
          </div>
          <img v-else-if="result?.output_image" :src="result.output_image" alt="推理结果" />
          <span v-else class="muted">运行后显示结果</span>
        </div>
      </div>
    </section>

    <section v-if="result" class="card table-card">
      <h2>预测明细</h2>
      <el-table v-if="result.output_type === 'classification'" :data="result.predictions">
        <el-table-column prop="rank" label="排名" width="90" />
        <el-table-column prop="label" label="类别" />
        <el-table-column label="置信度" width="160">
          <template #default="{ row }">{{ formatPercent(row.confidence) }}</template>
        </el-table-column>
      </el-table>

      <el-table v-else-if="result.output_type === 'semantic_segmentation'" :data="result.predictions">
        <el-table-column prop="class_id" label="类别 ID" width="110" />
        <el-table-column prop="label" label="类别" />
        <el-table-column prop="pixels" label="像素数" width="140" />
        <el-table-column label="占比" width="160">
          <template #default="{ row }">{{ formatPercent(row.ratio) }}</template>
        </el-table-column>
      </el-table>

      <el-table v-else :data="result.predictions">
        <el-table-column prop="index" label="序号" width="90" />
        <el-table-column prop="label" label="类别" />
        <el-table-column label="置信度" width="160">
          <template #default="{ row }">{{ formatPercent(row.confidence) }}</template>
        </el-table-column>
        <el-table-column label="位置">
          <template #default="{ row }">{{ formatGeometry(row) }}</template>
        </el-table-column>
      </el-table>
    </section>
  </AppShell>
</template>

<script setup lang="ts">
import { ElMessage } from 'element-plus'
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'

type ModelRow = {
  id: number
  name: string
  model_name: string
  task_type: string
  inference_available: boolean
}

type InferenceResult = {
  model_id: number
  model_name: string
  task_type: string
  output_type: 'classification' | 'semantic_segmentation' | 'vision'
  output_image: string
  predictions: Array<Record<string, any>>
  summary: Record<string, any>
}

const models = ref<ModelRow[]>([])
const selectedModelId = ref<number | null>(null)
const selectedFile = ref<File | null>(null)
const previewUrl = ref<string | null>(null)
const result = ref<InferenceResult | null>(null)
const running = ref(false)
const runtimeDevices = ref<string[]>(['cpu'])
const imageSizeOptions = [224, 320, 416, 512, 640, 768, 1024]

const form = reactive({
  confidence: 0.25,
  imageSize: 640,
  device: 'auto',
})

const availableModels = computed(() => models.value.filter((model) => model.inference_available))
const canRun = computed(() => Boolean(selectedModelId.value && selectedFile.value && !running.value))
const topClassificationPrediction = computed(() => {
  if (result.value?.output_type !== 'classification') return null
  const topFromSummary = result.value.summary?.top_prediction
  const top = topFromSummary || result.value.predictions[0]
  if (!top) return null
  return {
    label: String(top.label ?? top.class_id ?? '-'),
    confidence: typeof top.confidence === 'number' ? top.confidence : undefined,
  }
})

function taskName(taskType: string) {
  const names: Record<string, string> = {
    classification: '图像分类',
    detection: '目标检测',
    instance_segmentation: '实例分割',
    segmentation: '语义分割',
    pose: '姿态估计',
    obb: '旋转框检测',
  }
  return names[taskType] || taskType
}

function deviceLabel(device: string) {
  return device === 'cpu' ? 'CPU' : `CUDA ${device}`
}

function formatPercent(value: unknown) {
  if (typeof value !== 'number') return '-'
  return `${(value * 100).toFixed(2)}%`
}

function formatGeometry(row: Record<string, any>) {
  if (Array.isArray(row.box_xyxy)) {
    return row.box_xyxy.map((value: number) => value.toFixed(1)).join(', ')
  }
  if (Array.isArray(row.polygon)) {
    return `${row.polygon.length} 点`
  }
  if (Array.isArray(row.keypoints)) {
    return `${row.keypoints.length} 关键点`
  }
  return '-'
}

function setPreview(file: File | null) {
  if (previewUrl.value) {
    URL.revokeObjectURL(previewUrl.value)
  }
  previewUrl.value = file ? URL.createObjectURL(file) : null
}

function handleFileChange(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0] || null
  selectedFile.value = file
  result.value = null
  setPreview(file)
}

async function loadModels() {
  const { data } = await http.get<ModelRow[]>('/models')
  models.value = data
  selectedModelId.value = availableModels.value[0]?.id || null
}

async function loadRuntime() {
  const { data } = await http.get<{ devices: string[] }>('/system/runtime')
  runtimeDevices.value = data.devices?.length ? data.devices : ['cpu']
}

async function runInference() {
  if (!selectedModelId.value || !selectedFile.value) return
  const payload = new FormData()
  payload.append('file', selectedFile.value)
  payload.append('confidence', String(form.confidence))
  payload.append('image_size', String(form.imageSize))
  payload.append('device', form.device)

  running.value = true
  try {
    const { data } = await http.post<InferenceResult>(`/inference/models/${selectedModelId.value}/predict`, payload, {
      timeout: 120000,
    })
    result.value = data
  } catch (error: any) {
    ElMessage.error(error.response?.data?.detail || error.message || '推理失败')
  } finally {
    running.value = false
  }
}

onMounted(async () => {
  await Promise.all([loadModels(), loadRuntime()])
})

onBeforeUnmount(() => {
  if (previewUrl.value) {
    URL.revokeObjectURL(previewUrl.value)
  }
})
</script>
