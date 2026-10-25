<template>
  <AppShell>
    <h1 class="page-title">训练监控</h1>
    <div class="toolbar">
      <el-button type="primary" :loading="starting" :disabled="isActiveJob" @click="startJob">
        {{ canResumeJob ? '恢复训练' : '开始训练' }}
      </el-button>
      <el-button type="danger" :loading="stopping" :disabled="!canStopJob" @click="stopJob">停止训练</el-button>
      <el-button @click="router.push(`/training/create?from_job_id=${jobId}`)">调参重训</el-button>
      <el-button @click="loadAll">刷新</el-button>
    </div>

    <section class="card">
      <el-alert
        v-if="job.status === 'stopped' && job.model_version?.status === 'interrupted'"
        title="训练已中断，best.pt 已登记为推理权重，last.pt 已登记为恢复权重。"
        type="warning"
        show-icon
        :closable="false"
        style="margin-bottom: 12px"
      />
      <el-descriptions :column="3" border>
        <el-descriptions-item label="任务 ID">{{ job.id }}</el-descriptions-item>
        <el-descriptions-item label="状态">{{ job.status }}</el-descriptions-item>
        <el-descriptions-item label="进度">{{ job.progress }}%</el-descriptions-item>
        <el-descriptions-item label="模型">{{ job.model_name }}</el-descriptions-item>
        <el-descriptions-item label="指标">{{ job.selected_metrics?.join(', ') }}</el-descriptions-item>
        <el-descriptions-item label="错误">{{ job.error_message || '-' }}</el-descriptions-item>
      </el-descriptions>
    </section>

    <section class="card metrics-card">
      <el-alert
        v-if="showNoTestMetricsHint"
        title="当前数据集版本未划分测试集，所以本次训练只会显示训练集和验证集指标。需要测试集指标时，请重新生成数据集版本并设置测试集比例后再训练。"
        type="warning"
        show-icon
        :closable="false"
        style="margin-bottom: 12px"
      />
      <el-table :data="pagedMetrics" style="width: 100%">
        <el-table-column prop="epoch" label="Epoch" width="100" />
        <el-table-column prop="split" label="Split" width="100" />
        <el-table-column prop="metric_key" label="指标" />
        <el-table-column prop="metric_value" label="值" width="140" />
      </el-table>
      <div class="toolbar metric-pagination">
        <el-button size="small" :disabled="metricPage <= 1" @click="goFirstPage">首页</el-button>
        <el-button size="small" :disabled="metricPage <= 1" @click="previousPage">上一页</el-button>
        <span class="muted">第 {{ metricPage }} / {{ totalMetricPages }} 页，共 {{ metrics.length }} 条</span>
        <el-input-number
          v-model="pageInput"
          size="small"
          :min="1"
          :max="totalMetricPages"
          :precision="0"
          controls-position="right"
          style="width: 130px"
          @change="jumpToPage"
        />
        <el-button size="small" :disabled="metricPage >= totalMetricPages" @click="nextPage">下一页</el-button>
        <el-button size="small" :disabled="metricPage >= totalMetricPages" @click="goLastPage">末页</el-button>
      </div>
    </section>

    <section class="card log-card">
      <div class="log-header">
        <h2>训练日志</h2>
        <div class="toolbar">
          <el-switch v-model="autoScrollLogs" active-text="自动滚动" />
          <el-button size="small" :loading="logsLoading" @click="refreshLogs">刷新日志</el-button>
          <el-button size="small" @click="clearLogDisplay">清空显示</el-button>
        </div>
      </div>
      <p v-if="logNotice" class="muted log-notice">{{ logNotice }}</p>
      <pre ref="logPanel" class="log-panel">{{ logs || '日志文件尚未生成。点击开始训练后，这里会显示训练输出。' }}</pre>
    </section>
  </AppShell>
</template>

<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'

type LogResponse = {
  available: boolean
  text: string
  next_offset: number
  file_size: number
  truncated: boolean
  reset: boolean
}

const route = useRoute()
const router = useRouter()
const jobId = Number(route.params.jobId)
const METRIC_PAGE_SIZE = 10
const job = ref<Record<string, any>>({})
const metrics = ref<Record<string, any>[]>([])
const logs = ref('')
const logOffset = ref<number | undefined>()
const logNotice = ref('')
const logsLoading = ref(false)
const autoScrollLogs = ref(true)
const logPanel = ref<HTMLElement | null>(null)
const starting = ref(false)
const stopping = ref(false)
const metricPage = ref(1)
const pageInput = ref(1)
let refreshTimer: number | undefined

const isActiveJob = computed(() => ['queued', 'running', 'stopping'].includes(String(job.value.status || '')))
const canStopJob = computed(
  () => ['queued', 'running'].includes(String(job.value.status || '')) && !stopping.value,
)
const canResumeJob = computed(
  () => job.value.status === 'stopped' && Boolean(job.value.model_version?.resume_available),
)
const totalMetricPages = computed(() => Math.max(1, Math.ceil(metrics.value.length / METRIC_PAGE_SIZE)))
const hasTestMetrics = computed(() =>
  metrics.value.some((metric) => metric.split === 'test' || String(metric.metric_key || '').startsWith('test/')),
)
const showNoTestMetricsHint = computed(() => {
  const version = job.value.dataset_version
  if (!version) {
    return false
  }
  return Number(version.test_ratio || 0) <= 0 && !hasTestMetrics.value
})
const pagedMetrics = computed(() => {
  const start = (metricPage.value - 1) * METRIC_PAGE_SIZE
  return metrics.value.slice(start, start + METRIC_PAGE_SIZE)
})

function errorMessage(error: unknown) {
  const responseError = error as { response?: { data?: { detail?: string } }; message?: string }
  return responseError.response?.data?.detail || responseError.message || '操作失败'
}

async function load() {
  const [jobRes, metricsRes] = await Promise.all([
    http.get(`/training/jobs/${jobId}`),
    http.get(`/training/jobs/${jobId}/metrics`),
  ])
  job.value = jobRes.data
  metrics.value = metricsRes.data
  clampMetricPage()
}

async function loadLogs(options: { reset?: boolean } = {}) {
  if (logsLoading.value) return
  logsLoading.value = true
  try {
    const params: Record<string, number> = {}
    if (!options.reset && logOffset.value !== undefined) {
      params.offset = logOffset.value
    }
    const { data } = await http.get<LogResponse>(`/training/jobs/${jobId}/logs`, { params })
    const replaceContent = options.reset || data.reset || logOffset.value === undefined
    const prefix = data.truncated && replaceContent ? '[日志较长，仅显示最近部分]\n' : ''
    if (replaceContent) {
      logs.value = `${prefix}${data.text || ''}`
    } else if (data.text) {
      logs.value += data.text
    }
    logOffset.value = data.next_offset
    logNotice.value = data.available
      ? data.truncated
        ? '日志增长较快，当前响应只返回了一段内容，后续会继续追加。'
        : ''
      : '日志文件尚未生成。'
    await scrollLogToBottom()
  } catch (error) {
    logNotice.value = errorMessage(error)
  } finally {
    logsLoading.value = false
  }
}

async function loadAll() {
  await Promise.all([load(), loadLogs()])
}

function clampMetricPage() {
  const nextPage = Math.min(Math.max(metricPage.value, 1), totalMetricPages.value)
  metricPage.value = nextPage
  pageInput.value = nextPage
}

function setMetricPage(page: number | null | undefined) {
  if (page == null) {
    pageInput.value = metricPage.value
    return
  }
  const nextPage = Math.min(Math.max(Math.trunc(page), 1), totalMetricPages.value)
  metricPage.value = nextPage
  pageInput.value = nextPage
}

function goFirstPage() {
  setMetricPage(1)
}

function previousPage() {
  setMetricPage(metricPage.value - 1)
}

function nextPage() {
  setMetricPage(metricPage.value + 1)
}

function goLastPage() {
  setMetricPage(totalMetricPages.value)
}

function jumpToPage(value: number | null | undefined) {
  setMetricPage(value)
}

async function scrollLogToBottom() {
  if (!autoScrollLogs.value) return
  await nextTick()
  if (logPanel.value) {
    logPanel.value.scrollTop = logPanel.value.scrollHeight
  }
}

function clearLogDisplay() {
  logs.value = ''
  logNotice.value = '已清空当前显示，后续新日志会继续追加。'
}

async function refreshLogs() {
  logOffset.value = undefined
  logs.value = ''
  await loadLogs({ reset: true })
}

async function startJob() {
  starting.value = true
  try {
    logOffset.value = undefined
    logs.value = ''
    logNotice.value = ''
    const { data } = await http.post(`/training/jobs/${jobId}/start`, undefined, { timeout: 120000 })
    if (data.queue_warning) {
      ElMessage.warning(data.queue_warning)
    } else if (data.resumed) {
      ElMessage.success('已从 last.pt 恢复训练')
    } else {
      ElMessage.success('训练已启动')
    }
    await load()
    await loadLogs({ reset: true })
  } catch (error) {
    ElMessage.error(errorMessage(error))
    await loadAll()
  } finally {
    starting.value = false
  }
}

async function stopJob() {
  stopping.value = true
  try {
    await http.post(`/training/jobs/${jobId}/stop`)
    ElMessage.success('已发送停止请求')
    await loadAll()
  } catch (error) {
    ElMessage.error(errorMessage(error))
    await loadAll()
  } finally {
    stopping.value = false
  }
}

onMounted(async () => {
  await loadAll()
  refreshTimer = window.setInterval(() => {
    const wasActive = isActiveJob.value
    void load().then(() => {
      if (wasActive || isActiveJob.value) {
        void loadLogs()
      }
    })
  }, 2000)
})

onBeforeUnmount(() => {
  if (refreshTimer) {
    window.clearInterval(refreshTimer)
  }
})
</script>

<style scoped>
.metrics-card,
.log-card {
  margin-top: 16px;
}

.log-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 10px;
}

.log-header h2 {
  margin: 0;
  font-size: 20px;
}

.log-notice {
  margin: 0 0 8px;
}

.log-panel {
  height: 320px;
  margin: 0;
  padding: 14px;
  overflow: auto;
  border: 1px solid #2d3748;
  border-radius: 8px;
  background: #080c14;
  color: #d6e4ff;
  font-family: Consolas, 'Courier New', monospace;
  font-size: 13px;
  line-height: 1.55;
  white-space: pre-wrap;
  word-break: break-word;
}
</style>
