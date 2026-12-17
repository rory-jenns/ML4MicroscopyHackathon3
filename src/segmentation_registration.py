"""Interactive selected-component similarity registration for Section II."""
import json
from pathlib import Path
from io import BytesIO
import numpy as np
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
import ipywidgets as w
from IPython.display import display, clear_output, Image
from .registration_2d import similarity_matrix, warp_to_fixed


from .segmentation_features import segment_features


def fit_similarity(fixed, moving):
    f,m = np.asarray(fixed,float),np.asarray(moving,float)
    fc,mc = f.mean(0),m.mean(0); x=m-mc; y=f-fc
    den=np.sum(x*x)
    if den < 1e-8 or np.sum(y*y)<1e-8: raise ValueError('Distinct feature centres required')
    u,s,vt=np.linalg.svd(x.T@y); d=np.eye(2); d[-1,-1]=np.linalg.det(vt.T@u.T)
    r=vt.T@d@u.T; scale=np.sum(s*np.diag(d))/den
    if scale<=0: raise ValueError('Invalid scale')
    M=np.eye(3); M[:2,:2]=scale*r; M[:2,2]=fc-scale*r@mc
    return M


def create_registration_interface(data,data_processed,voxel_sizes=None, defaults_path='config/registration_segmentation_defaults.json'):
    if not data_processed.get('preprocessing_valid',True): raise ValueError('Correct Cell 2 settings first')
    rois=dict(data_processed.get('registration_rois',{})); masks=data_processed.get('registration_masks',{})
    def crop(a,k):
        b=rois.get(k)
        if b is None:return np.asarray(a).copy()
        x,y,X,Y=b; return np.asarray(a)[y:Y,x:X].copy()
    def origin(k):
        t=np.eye(3); b=rois.get(k)
        if b is not None:t[:2,2]=b[:2]
        return t
    f=crop(data_processed['SXT_central_slice_filtered'],'SXT'); m=crop(data_processed['ET_LFOV_filtered'],'ET_LFOV')
    fm=crop(masks.get('SXT',np.ones_like(data_processed['SXT_central_slice_filtered'],bool)),'SXT').astype(bool)&np.isfinite(f)
    mm=crop(masks.get('ET_LFOV',np.ones_like(data_processed['ET_LFOV_filtered'],bool)),'ET_LFOV').astype(bool)&np.isfinite(m)
    result,transforms={},{}; state={}; pairs=[]; path=Path(defaults_path)
    def num(label,value):return w.FloatText(description=label,value=value,style={'description_width':'initial'})
    controls={'scale':num('Initial scale',float(np.sqrt(f.size/m.size))),'angle':num('Angle (deg)',0),'dx':num('X shift',0),'dy':num('Y shift',0)}
    def seg_controls():return {'method':w.Dropdown(options=['intensity','gradient','frangi','sato','meijering'],description='Method'),'sigma_min':w.BoundedFloatText(min=.3,max=100,value=1,description='Min scale'),'sigma_max':w.BoundedFloatText(min=.3,max=100,value=6,description='Max scale'),'num_scales':w.BoundedIntText(min=1,max=20,value=6,description='Scales'),'response_threshold':w.FloatSlider(min=0,max=1,step=.01,value=.25,description='Response',continuous_update=False),'mask_dilation':w.BoundedIntText(min=0,max=100,value=2,description='Mask dilation'),'polarity':w.Dropdown(options=['dark','bright'],description='Polarity'),'threshold':w.FloatSlider(min=0,max=100,value=25,description='Percentile',continuous_update=False),'sigma':num('Smooth sigma',1),'area':w.BoundedIntText(min=1,max=100000000,value=30,description='Min area'),'opening':w.BoundedIntText(min=0,max=100,value=0,description='Opening'),'closing':w.BoundedIntText(min=0,max=100,value=1,description='Closing'),'fill':w.Checkbox(value=False,description='Fill holes')}
    sc,ec=seg_controls(),seg_controls(); status=w.Output(); view=w.Output(); pairview=w.Label(); fs=w.Dropdown(description='SXT object'); es=w.Dropdown(description='ET object')
    def vals(c):return {k:v.value for k,v in c.items()}
    def report(msg):
        with status:clear_output(wait=True);print(msg)
    def save():
        path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps({'initial':vals(controls),'SXT':vals(sc),'ET':vals(ec)},indent=2,allow_nan=False))
    if path.exists():
        try:
            cfg=json.loads(path.read_text())
            for key,c in [('initial',controls),('SXT',sc),('ET',ec)]:
                for k,v in cfg.get(key,{}).items():
                    if k in c:c[k].value=v
        except Exception as exc:report(f'Defaults not loaded: {exc}')
    def button(label,fn):
        b=w.Button(description=label,layout=w.Layout(width='230px'))
        def callback(_):
            try:fn()
            except Exception as exc:report(str(exc))
        b.on_click(callback);return b
    def render(rows):
        with plt.ioff():
            fig,axes=plt.subplots(len(rows),2,figsize=(12,5*len(rows)),squeeze=False)
            for row,axs in zip(rows,axes):
                for (a,title,lab),ax in zip(row,axs):
                    ax.imshow(a,cmap='gray' if not lab else 'nipy_spectral',interpolation='nearest');ax.set_title(title)
                    if lab:
                        for i in np.unique(a):
                            if i:
                                y,x=ndi.center_of_mass(a==i);ax.text(x,y,str(i),color='white',fontsize=8)
            fig.tight_layout();buf=BytesIO();fig.savefig(buf,format='png');plt.close(fig)
        with view:clear_output(wait=True);display(Image(data=buf.getvalue()))
    def initial():
        p=vals(controls)
        if p['scale']<=0 or not np.isfinite(list(p.values())).all():raise ValueError('Invalid initial parameters')
        M=similarity_matrix(p['scale'],p['angle'],p['dx'],p['dy'],f.shape,m.shape)
        a=warp_to_fixed(m,M,f.shape); valid=(warp_to_fixed(mm.astype(float),M,f.shape)>=.999)&np.isfinite(a)
        return M,a,valid
    def preview():
        M,a,v=initial();render([[(np.where(fm,f,np.nan),'SXT reference',False),(np.where(v,a,np.nan),'ET initial preview',False)]])
    def confirm():
        M,a,v=initial();state.clear();state.update(M=M,a=a,v=v);pairs.clear();pairview.value='';result.clear();transforms.clear()
        transforms.update(M1_initial_ROI=M,M1_initial=origin('SXT')@M@np.linalg.inv(origin('ET_LFOV')))
        result.update(SXT_ROI_initial=f.copy(),ET_LFOV_ROI_initial=a,initial_settings=vals(controls));save();preview();report('Initial alignment saved. Update segmentation next.')
    def update():
        if 'M' not in state:raise ValueError('Save initial alignment first')
        for k in ['M1','M1_ROI','M1_refinement']:transforms.pop(k,None)
        for k in list(result):
            if k not in ['SXT_ROI_initial','ET_LFOV_ROI_initial','initial_settings']:result.pop(k)
        FR,F,FV=segment_features(f,fm,vals(sc)); ER,E,EV=segment_features(state['a'],state['v'],vals(ec)); result.update(SXT_feature_response=FR,ET_feature_response=ER,SXT_segmentation=F>0,ET_segmentation=E>0,SXT_labels=F,ET_labels=E,SXT_segmentation_valid_mask=FV,ET_segmentation_valid_mask=EV,segmentation_parameters={'SXT':vals(sc),'ET':vals(ec)});state.update(F=F,E=E,seg_settings=(vals(sc),vals(ec))); pairs.clear();pairview.value=''
        fs.options=[int(i) for i in np.unique(F) if i];es.options=[int(i) for i in np.unique(E) if i]
        render([[(np.where(fm,f,np.nan),'SXT initial',False),(np.where(state['v'],state['a'],np.nan),'ET initial',False)],[(FR,'SXT feature response',False),(ER,'ET feature response',False)],[(np.where(F>0,f,np.nan),'SXT segmented pixels',False),(np.where(E>0,state['a'],np.nan),'ET segmented pixels',False)],[(F,'SXT labelled objects',True),(E,'ET labelled objects',True)]])
        report('Choose corresponding object IDs; segmentation changes clear pairs.')
    def add():
        if fs.value is None or es.value is None:raise ValueError('No objects available')
        if any(fs.value==a or es.value==b for a,b in pairs):raise ValueError('Object already paired')
        pairs.append((fs.value,es.value));pairview.value=str(pairs)
    def clear():pairs.clear();pairview.value=''
    def run():
        if state.get('seg_settings') != (vals(sc),vals(ec)):raise ValueError('Update segmentation after changing parameters')
        if len(pairs)<2:raise ValueError('Select at least two distinct pairs; three or more recommended')
        F,E=state['F'],state['E']; fc=np.array([ndi.center_of_mass(F==a)[::-1] for a,b in pairs]);ec=np.array([ndi.center_of_mass(E==b)[::-1] for a,b in pairs]);D=fit_similarity(fc,ec);M=D@state['M'];full=origin('SXT')@M@np.linalg.inv(origin('ET_LFOV'))
        a=warp_to_fixed(m,M,f.shape);v=fm&(warp_to_fixed(mm.astype(float),M,f.shape)>=.999)&np.isfinite(a)
        transforms.update(M1=full,M1_ROI=M,M1_refinement=D)
        residual=np.linalg.norm(ec@D[:2,:2].T+D[:2,2]-fc,axis=1)
        result.update(ET_LFOV_filtered_ROI_M1=a,ET_LFOV_ROI_M1=warp_to_fixed(crop(data['ET_LFOV'],'ET_LFOV'),M,f.shape),M1_ROI_valid_mask=v,SXT_segmentation=F>0,ET_segmentation=E>0,M1_info={'pairs':list(pairs),'centroid_residual_px':residual.tolist(),'segmentation_settings':{'SXT':vals(sc),'ET':vals(ec_controls)}})
        render([[(np.where(fm,f,np.nan),'SXT reference',False),(np.where(state['v'],state['a'],np.nan),'ET initial',False)],[(np.where(np.isin(F,[p[0] for p in pairs]),F,0),'Selected SXT',True),(np.where(np.isin(E,[p[1] for p in pairs]),E,0),'Selected ET',True)],[(np.where(v,f,np.nan),'SXT final',False),(np.where(v,a,np.nan),'ET registered',False)]])
        report(f'Centroid residuals (pixels): {residual}. Check independent structures for accuracy.')
    ec_controls=ec
    display(w.VBox([w.HTML('<h3>A. Initial alignment</h3>'),w.HBox(list(controls.values())),w.HBox([button('Preview initial alignment',preview),button('Save initial alignment',confirm)]),w.HTML('<h3>B. Independent segmentation</h3>'),w.HBox([w.VBox([w.HTML('SXT'),*sc.values()]),w.VBox([w.HTML('ET'),*ec.values()])]),button('Update segmentation',update),w.HTML('<h3>C. Pair labelled structures</h3>'),w.HBox([fs,es,button('Add pair',add),button('Clear pairs',clear)]),pairview,w.HBox([button('Run feature registration',run),button('Save all defaults',lambda:(save(),report(f'Saved {path}')))]),status,view]));preview()
    return result,transforms
