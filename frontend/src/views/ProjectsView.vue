<template>
  <AppShell>
    <h1 class="page-title">项目与数据集</h1>

    <section class="card">
      <h3>创建项目</h3>
      <div class="project-create-grid">
        <el-input v-model="projectForm.name" placeholder="项目名称" />
        <el-input v-model="projectForm.description" placeholder="描述" />
        <el-button class="form-submit-button" type="primary" :disabled="!projectForm.name.trim()" @click="createProject">
          创建项目
        </el-button>
      </div>
    </section>

    <section class="card">
      <h3>创建数据集</h3>
      <div class="dataset-create-grid">
        <el-select v-model="datasetForm.project_id" placeholder="选择项目">
          <el-option v-for="project in projects" :key="project.id" :label="project.name" :value="project.id" />
        </el-select>
        <el-input v-model="datasetForm.name" placeholder="数据集名称" />
        <el-select v-model="datasetForm.task_type">
          <el-option label="目标检测" value="detection" />
          <el-option label="语义分割 (U-Net)" value="segmentation" />
          <el-option label="实例分割 (YOLO)" value="instance_segmentation" />
          <el-option label="图像分类" value="classification" />
          <el-option label="姿态估计" value="pose" />
          <el-option label="旋转框检测" value="obb" />
        </el-select>
        <el-button class="form-submit-button" type="primary" :disabled="!canCreateDataset" @click="createDataset">
          创建数据集
        </el-button>
      </div>
    </section>

    <section class="card table-card">
      <h3>数据集列表</h3>
      <el-table :data="datasets" style="width: 100%">
        <el-table-column label="序号" width="80">
          <template #default="{ $index }">
            {{ $index + 1 }}
          </template>
        </el-table-column>
        <el-table-column prop="name" label="数据集名称" min-width="180" show-overflow-tooltip />
        <el-table-column prop="project_id" label="项目 ID" width="100" />
        <el-table-column prop="task_type" label="任务类型" width="120" />
        <el-table-column prop="image_count" label="图片数" width="100" />
        <el-table-column label="操作" width="260" fixed="right">
          <template #default="{ row }">
            <el-button size="small" type="primary" @click="router.push(`/datasets/${row.id}`)">管理</el-button>
            <el-button
              v-if="row.task_type !== 'classification'"
              size="small"
              @click="router.push(`/datasets/${row.id}/annotate`)"
            >
              标注
            </el-button>
            <el-button
              size="small"
              type="danger"
              :loading="deletingDatasetIds.has(row.id)"
              @click="deleteDataset(row)"
            >
              删除
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </section>
  </AppShell>
</template>

<script setup lang="ts">
import { ElMessage, ElMessageBox } from 'element-plus'
import { computed, onMounted, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'

import { http } from '../api/http'
import AppShell from '../components/AppShell.vue'
import { visibleDatasets } from '../utils/datasets'

type ProjectRow = {
  id: number
  name: string
  description?: string
}

type DatasetRow = {
  id: number
  project_id: number
  name: string
  task_type: string
  image_count: number
}

const router = useRouter()
const projects = ref<ProjectRow[]>([])
const datasets = ref<DatasetRow[]>([])
const deletingDatasetIds = ref(new Set<number>())
const projectForm = reactive({ name: '', description: '' })
const datasetForm = reactive({
  project_id: undefined as number | undefined,
  name: '',
  task_type: 'detection',
})

const canCreateDataset = computed(() => Boolean(datasetForm.project_id && datasetForm.name.trim()))

async function loadProjects() {
  const { data } = await http.get<ProjectRow[]>('/projects')
  projects.value = data
  if (!datasetForm.project_id && data.length) {
    datasetForm.project_id = data[0].id
  }
}

async function loadDatasets() {
  const { data } = await http.get<DatasetRow[]>('/datasets')
  datasets.value = visibleDatasets(data)
}

async function load() {
  await Promise.all([loadProjects(), loadDatasets()])
}

async function createProject() {
  try {
    await http.post('/projects', projectForm)
    projectForm.name = ''
    projectForm.description = ''
    await loadProjects()
    ElMessage.success('项目创建成功')
  } catch (error) {
    ElMessage.error(`创建项目失败：${getErrorMessage(error)}`)
  }
}

async function createDataset() {
  try {
    await http.post('/datasets', datasetForm)
    datasetForm.name = ''
    await loadDatasets()
    ElMessage.success('数据集创建成功')
  } catch (error) {
    ElMessage.error(`创建数据集失败：${getErrorMessage(error)}`)
  }
}

function getErrorMessage(error: unknown) {
  const response = (error as { response?: { data?: { detail?: unknown } } }).response
  const detail = response?.data?.detail
  if (typeof detail === 'string') {
    if (detail === 'Invalid token' || detail === 'Inactive or missing user') {
      return '登录已失效，请重新登录。'
    }
    if (detail === 'Dataset has queued or running training jobs') {
      return '该数据集存在排队中或运行中的训练任务，不能删除。'
    }
    return detail
  }
  return (error as { message?: string }).message || '删除失败'
}

function setDatasetDeleting(datasetId: number, isDeleting: boolean) {
  const next = new Set(deletingDatasetIds.value)
  if (isDeleting) {
    next.add(datasetId)
  } else {
    next.delete(datasetId)
  }
  deletingDatasetIds.value = next
}

async function deleteDataset(row: DatasetRow) {
  try {
    await ElMessageBox.confirm(
      `确定删除数据集「${row.name}」吗？这会同时删除图片、标签、标注、数据集版本、相关训练任务和模型记录。`,
      '删除数据集',
      {
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        type: 'warning',
        confirmButtonClass: 'el-button--danger',
      },
    )
  } catch {
    return
  }
  setDatasetDeleting(row.id, true)
  try {
    const { data } = await http.delete(`/datasets/${row.id}`)
    ElMessage.success(`已删除数据集，清理图片 ${data.deleted_images} 张，版本 ${data.deleted_versions} 个`)
    await loadDatasets()
  } catch (error) {
    ElMessage.error(`删除失败：${getErrorMessage(error)}`)
  } finally {
    setDatasetDeleting(row.id, false)
  }
}

onMounted(load)
</script>
