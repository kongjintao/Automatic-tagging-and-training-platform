<template>
  <AppShell>
    <h1 class="page-title">模型仓库</h1>
    <el-alert
      v-if="!models.length"
      title="模型会在训练完成或已有检查点的训练被中断后自动入库。"
      type="info"
      show-icon
      :closable="false"
      style="margin-bottom: 16px"
    />
    <el-table :data="models" class="card">
      <el-table-column prop="id" label="ID" width="80" />
      <el-table-column prop="name" label="名称" />
      <el-table-column prop="model_name" label="模型" width="140" />
      <el-table-column prop="training_job_id" label="训练任务" width="120" />
      <el-table-column label="状态" width="130">
        <template #default="{ row }">
          <el-tag :type="row.status === 'interrupted' ? 'warning' : 'success'">
            {{ row.status === 'interrupted' ? '中断训练模型' : '训练完成模型' }}
          </el-tag>
        </template>
      </el-table-column>
      <el-table-column label="指标">
        <template #default="{ row }">
          {{ formatMetrics(row.metrics) }}
        </template>
      </el-table-column>
      <el-table-column label="操作" width="220">
        <template #default="{ row }">
          <el-button
            size="small"
            type="primary"
            :disabled="row.inference_available === false"
            @click="downloadArtifact(row.id, 'inference')"
          >
            推理权重
          </el-button>
          <el-button
            size="small"
            :disabled="!row.resume_available"
            @click="downloadArtifact(row.id, 'resume')"
          >
            恢复权重
          </el-button>
        </template>
      </el-table-column>
    </el-table>
  </AppShell>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'

type ModelRow = {
  id: number
  name: string
  model_name: string
  training_job_id: number
  status: 'completed' | 'interrupted'
  inference_available: boolean
  resume_available: boolean
  metrics: Record<string, number | string> | null
}

const models = ref<ModelRow[]>([])

function formatMetrics(metrics: ModelRow['metrics']) {
  if (!metrics) return '-'
  return Object.entries(metrics)
    .slice(0, 4)
    .map(([key, value]) => `${key}: ${typeof value === 'number' ? value.toFixed(4) : value}`)
    .join(' | ')
}

async function loadModels() {
  const { data } = await http.get<ModelRow[]>('/models')
  models.value = data
}

async function downloadArtifact(modelId: number, artifact: 'inference' | 'resume') {
  const endpoint = artifact === 'resume' ? `/models/${modelId}/download-resume` : `/models/${modelId}/download`
  const response = await http.get(endpoint, { responseType: 'blob' })
  const url = URL.createObjectURL(response.data)
  const link = document.createElement('a')
  link.href = url
  link.download = `model-${modelId}-${artifact === 'resume' ? 'last' : 'best'}.pt`
  link.click()
  URL.revokeObjectURL(url)
}

onMounted(loadModels)
</script>
