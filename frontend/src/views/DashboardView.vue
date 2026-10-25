<template>
  <AppShell>
    <div class="page-heading">
      <h1 class="page-title">仪表盘</h1>
      <el-button @click="load">刷新</el-button>
    </div>

    <div class="grid grid-3">
      <section class="card">
        <div class="muted">项目</div>
        <h2>{{ stats.projects }}</h2>
      </section>
      <section class="card">
        <div class="muted">数据集</div>
        <h2>{{ stats.datasets }}</h2>
      </section>
      <section class="card">
        <div class="muted">训练任务</div>
        <h2>{{ stats.trainingJobs }}</h2>
      </section>
    </div>

    <section class="card" style="margin-top: 16px">
      <div class="toolbar">
        <h3 style="margin: 0">训练任务管理</h3>
        <el-button type="primary" @click="router.push('/training/create')">新建训练</el-button>
      </div>
      <el-table :data="jobs" style="width: 100%">
        <el-table-column prop="id" label="任务 ID" width="90" />
        <el-table-column prop="model_name" label="模型" min-width="120" />
        <el-table-column label="状态" width="120">
          <template #default="{ row }">
            <el-tag :type="statusTag(row.status)">{{ row.status }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column label="进度" width="180">
          <template #default="{ row }">
            <el-progress :percentage="Number(row.progress || 0)" :stroke-width="8" />
          </template>
        </el-table-column>
        <el-table-column label="错误" min-width="180">
          <template #default="{ row }">
            <span class="muted">{{ row.error_message || '-' }}</span>
          </template>
        </el-table-column>
        <el-table-column label="操作" width="430" fixed="right">
          <template #default="{ row }">
            <div class="toolbar compact-toolbar">
              <el-button
                size="small"
                type="primary"
                :loading="actionJobId === row.id && actionName === 'start'"
                :disabled="!canStart(row) || Boolean(actionJobId)"
                @click="startJob(row)"
              >
                开始
              </el-button>
              <el-button
                size="small"
                type="danger"
                :loading="actionJobId === row.id && actionName === 'stop'"
                :disabled="!canStop(row) || Boolean(actionJobId)"
                @click="stopJob(row)"
              >
                停止
              </el-button>
              <el-button size="small" @click="router.push(`/training/${row.id}/monitor`)">监控</el-button>
              <el-button size="small" @click="router.push(`/training/create?from_job_id=${row.id}`)">
                调参重训
              </el-button>
              <el-button
                size="small"
                type="danger"
                :loading="actionJobId === row.id && actionName === 'delete'"
                :disabled="!canDelete(row) || Boolean(actionJobId)"
                @click="deleteJob(row)"
              >
                删除
              </el-button>
            </div>
          </template>
        </el-table-column>
      </el-table>
    </section>
  </AppShell>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'
import { visibleDatasets } from '../utils/datasets'

type TrainingJobRow = {
  id: number
  dataset_version_id?: number
  task_type?: string
  model_name: string
  status: string
  progress: number
  error_message?: string | null
}

type ActionName = 'start' | 'stop' | 'delete' | ''

const router = useRouter()
const stats = reactive({ projects: 0, datasets: 0, trainingJobs: 0 })
const jobs = ref<TrainingJobRow[]>([])
const actionJobId = ref<number>()
const actionName = ref<ActionName>('')
let refreshTimer: number | undefined

const hasActiveJob = computed(() => jobs.value.some((job) => ['queued', 'running', 'stopping'].includes(job.status)))

function statusTag(status: string) {
  if (status === 'completed') return 'success'
  if (status === 'failed') return 'danger'
  if (status === 'running') return 'warning'
  if (status === 'queued' || status === 'stopping') return 'info'
  return ''
}

function canStart(row: TrainingJobRow) {
  return ['pending', 'failed', 'stopped'].includes(row.status)
}

function canStop(row: TrainingJobRow) {
  return ['queued', 'running'].includes(row.status)
}

function canDelete(row: TrainingJobRow) {
  return !['queued', 'running', 'stopping'].includes(row.status)
}

function errorMessage(error: unknown) {
  const responseError = error as { response?: { data?: { detail?: string } }; message?: string }
  return responseError.response?.data?.detail || responseError.message || '操作失败'
}

async function load() {
  const [projectsRes, datasetsRes, jobsRes] = await Promise.all([
    http.get('/projects'),
    http.get('/datasets'),
    http.get<TrainingJobRow[]>('/training/jobs'),
  ])
  const visibleDatasetRows = visibleDatasets(datasetsRes.data)
  stats.projects = projectsRes.data.length
  stats.datasets = visibleDatasetRows.length
  stats.trainingJobs = jobsRes.data.length
  jobs.value = jobsRes.data
}

async function startJob(row: TrainingJobRow) {
  actionJobId.value = row.id
  actionName.value = 'start'
  try {
    const { data } = await http.post(`/training/jobs/${row.id}/start`, undefined, { timeout: 120000 })
    if (data.queue_warning) {
      ElMessage.warning(data.queue_warning)
    } else {
      ElMessage.success('训练已启动')
    }
    await load()
  } catch (error) {
    ElMessage.error(errorMessage(error))
    await load()
  } finally {
    actionJobId.value = undefined
    actionName.value = ''
  }
}

async function stopJob(row: TrainingJobRow) {
  actionJobId.value = row.id
  actionName.value = 'stop'
  try {
    await http.post(`/training/jobs/${row.id}/stop`)
    ElMessage.success('已发送停止请求')
    await load()
  } catch (error) {
    ElMessage.error(errorMessage(error))
    await load()
  } finally {
    actionJobId.value = undefined
    actionName.value = ''
  }
}

async function deleteJob(row: TrainingJobRow) {
  try {
    await ElMessageBox.confirm(
      `确定删除训练任务 ${row.id} 吗？相关指标、模型仓库记录和本地训练文件会一起删除。`,
      '删除训练任务',
      {
        type: 'warning',
        confirmButtonText: '删除',
        cancelButtonText: '取消',
      },
    )
  } catch {
    return
  }

  actionJobId.value = row.id
  actionName.value = 'delete'
  try {
    await http.delete(`/training/jobs/${row.id}`)
    ElMessage.success('训练任务已删除')
    await load()
  } catch (error) {
    ElMessage.error(errorMessage(error))
    await load()
  } finally {
    actionJobId.value = undefined
    actionName.value = ''
  }
}

onMounted(async () => {
  await load()
  refreshTimer = window.setInterval(() => {
    if (hasActiveJob.value) {
      load()
    }
  }, 5000)
})

onBeforeUnmount(() => {
  if (refreshTimer) {
    window.clearInterval(refreshTimer)
  }
})
</script>
