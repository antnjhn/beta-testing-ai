import React, { useState, useEffect } from 'react'
import axios from 'axios'

const STAGES = [
  'Upload Script',
  'Parse Storyboard',
  'Generate Characters',
  'Render Scenes',
  'Compose Video'
]

type Status = 'idle' | 'running' | 'done' | 'failed'

function Stage({name, status}:{name:string, status:Status}){
  return (
    <div className={`stage ${status}`}>
      <div className="stage-name">{name}</div>
      <div className="stage-status">{status}</div>
    </div>
  )
}

export default function PipelinePage(): JSX.Element{
  const [statuses, setStatuses] = useState<Status[]>(STAGES.map(()=> 'idle'))
  const [running, setRunning] = useState(false)
  const [file, setFile] = useState<File | null>(null)
  const [storyboardFile, setStoryboardFile] = useState<File | null>(null)
  const [projectId, setProjectId] = useState<number | null>(null)
  const [projectStatus, setProjectStatus] = useState<any>(null)
  const [useSimulation, setUseSimulation] = useState(false)

  useEffect(() => {
    let t: number | undefined
    if(projectId){
      t = window.setInterval(async ()=>{
        try{
          const res = await axios.get(`/api/projects/${projectId}/status`)
          setProjectStatus(res.data)
          // map simple statuses to our UI
          const s = mapProjectStatusToStages(res.data.project?.status || res.data.project?.state || 'created')
          setStatuses(s)
          if(res.data.project?.status === 'completed'){
            setRunning(false)
            window.clearInterval(t)
          }
        }catch(e){
          // ignore for now
        }
      }, 1500)
    }

    return ()=>{ if(t) window.clearInterval(t) }
  }, [projectId])

  function mapProjectStatusToStages(status: string){
    // Very simple mapping to progress UI
    const next: Status[] = ['idle','idle','idle','idle','idle']
    if(status === 'processing'){
      next[0] = 'running'
    }
    if(status === 'characters_extracted'){
      next[0] = 'done'
      next[1] = 'running'
    }
    if(status === 'references_generated'){
      next[0] = 'done'
      next[1] = 'done'
      next[2] = 'running'
    }
    if(status === 'storyboard_analyzed'){
      next[0]=next[1]=next[2]='done'
      next[3] = 'running'
    }
    if(status === 'videos_generated' || status === 'completed'){
      next[0]=next[1]=next[2]=next[3]= 'done'
      next[4] = status === 'completed' ? 'done' : 'running'
    }
    if(status === 'failed'){
      next[0] = 'failed'
    }
    return next
  }

  async function uploadAndCreateProject(){
    if(!file) return
    const fd = new FormData()
    fd.append('name', file.name.replace(/\.[^.]+$/, ''))
    fd.append('script', file)
    if(storyboardFile) fd.append('storyboard', storyboardFile)

    setRunning(true)
    try{
      const res = await axios.post('/api/projects', fd, {
        headers: {'Content-Type': 'multipart/form-data'}
      })
      setProjectId(res.data.project_id)
      setProjectStatus({status: res.data.status})
      setStatuses(mapProjectStatusToStages('processing'))

      // start pipeline (pass form param to choose simulation)
      const runForm = new FormData()
      runForm.append('use_simulation', useSimulation ? 'true' : 'false')
      await axios.post(`/api/projects/${res.data.project_id}/run`, runForm)

    }catch(e){
      console.error(e)
      setRunning(false)
    }
  }

  function reset(){
    setStatuses(STAGES.map(()=> 'idle'))
    setRunning(false)
    setFile(null)
    setProjectId(null)
    setProjectStatus(null)
  }

  return (
    <div className="pipeline">
      <div className="controls">
        <div style={{display:'flex', gap:8}}>
          <label>Script: <input type="file" onChange={e=> setFile(e.target.files ? e.target.files[0] : null)} /></label>
          <label>Storyboard: <input type="file" onChange={e=> setStoryboardFile(e.target.files ? e.target.files[0] : null)} /></label>
          <label style={{display:'flex', alignItems:'center', gap:6}}>Simulate
            <input type="checkbox" checked={useSimulation} onChange={e=> setUseSimulation(e.target.checked)} />
          </label>
        </div>
        <div style={{marginTop:8}}>
          <button onClick={uploadAndCreateProject} disabled={!file || running}>Upload & Run</button>
          <button onClick={reset}>Reset</button>
        </div>
      </div>

      <div style={{marginBottom:12}}>
        {projectId ? <div>Project ID: {projectId}</div> : <div>No project yet</div>}
        {projectStatus && <pre style={{color:'#cbd5e1'}}>{JSON.stringify(projectStatus, null, 2)}</pre>}
      </div>

      <div className="stages">
        {STAGES.map((s, i)=> (
          <Stage key={s} name={s} status={statuses[i]} />
        ))}
      </div>

      {projectStatus && projectStatus.videos && projectStatus.videos.length > 0 && (
        <div style={{marginTop:16}}>
          <h3>Generated videos</h3>
          <ul>
            {projectStatus.videos.map((v:any)=> (
              <li key={v.id}><a href={v.path} target="_blank" rel="noreferrer">{v.path}</a> - {v.status}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
