import sys,os,shlex,time,argparse
from pathlib import Path
from dataclasses import replace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from link_assets import prepare,TEACHER,V

if __name__=='__main__':
    if '--worker' not in sys.argv:
        name=sys.argv[1];assert name in ('link3_D_1220','link3_D_probe') and name.isidentifier()
        out=V/name;out.mkdir(exist_ok=True);os.environ['LINK_OUT']=str(out)
        assert not list(out.glob('model_*.pt'))
        prepare(out)
        from check_link import check
        check(out)
        if '--preflight' in sys.argv:
            import link_student,torch
            from link_assets import SOURCE,FROZEN,FROZEN_SHA
            initial=torch.load(SOURCE,map_location='cpu',weights_only=False)
            ref=torch.load(FROZEN,map_location='cpu',weights_only=False)
            assert initial['iter']==21500 and ref['iter']==16500 and initial['link2']['parent_sha']==FROZEN_SHA
            assert initial['link2']['skill_probs']==ref['skill_sampling']['probs']
            assert len(initial['optimizer_state_dict']['state'])==29
            assert {int(s['step']) for s in initial['optimizer_state_dict']['state'].values()}=={21501*192}
            for key,v in initial['model_state_dict'].items():
                assert torch.isfinite(v).all() and ref['model_state_dict'][key].shape==v.shape
            print('RESUME_OK',initial['link2']['clock'],initial['learning_rate'],sorted({k.split('.')[0] for k in initial['model_state_dict']}))
            print('IMPORT_OK',link_student.FIRST,link_student.LAST);sys.exit()
        assert len(set(os.environ['CUDA_VISIBLE_DEVICES'].split(',')))==2
        os.environ['PYTHONPATH']=os.pathsep.join((str(HERE),str(HERE.parent),os.environ['PYTHONPATH']))
        py=[sys.executable]+(['-S'] if sys.flags.no_site else [])
        os.execv(sys.executable,py+['-m','torch.distributed.run','--standalone','--nproc-per-node=2','--max-restarts=0','--no-python']+py+['-u',str(HERE/'train_link.py'),'--worker'])
    rank=int(os.environ['LOCAL_RANK']);out=Path(os.environ['LINK_OUT']);kit=out/f'kit{rank}';kit.mkdir(exist_ok=True)
    flags=shlex.split(os.environ['PHP_KIT_ARGS']);flags[flags.index('--portable-root')+1]=str(kit)
    flags.extend([f'--/renderer/activeGpu={rank}',f'--/log/file={kit}/isaac.log']);os.environ['PHP_KIT_ARGS']=shlex.join(flags)
    sys.argv=sys.argv[:1];time.sleep(4*rank)
    import torch
    from vision_student import configuration
    from holosoma.train_agent import train
    from holosoma.utils.sim_utils import setup_simulator_imports
    torch.set_num_threads(4)
    cfg=configuration(argparse.Namespace(manifest=out/'input.json',root=out,iterations=26501,save_interval=500,num_mini_batches=96,seed=37,num_envs=8192,label=out.name,teacher=TEACHER))
    cfg=replace(cfg,algo=replace(cfg.algo,_target_='link_student.LinkStudent'))
    c=cfg.algo.config
    assert (c.num_steps_per_env,c.num_learning_epochs,c.dagger_loss_coef,c.distillation_warmup_steps,c.num_mini_batches)==(24,2,10.,0,96)
    setup_simulator_imports(cfg);train(cfg)
