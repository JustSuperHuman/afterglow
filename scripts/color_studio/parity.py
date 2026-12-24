"""Check every native helper transform and every body control against authoring."""
from studio import *

def check(who,tag,validation=False,reference='baseline',check_weights=True):
    a=Model(who,tag,weld=False).load(validation,source=reference,extras=False).set_weights()
    test=a.load_capture(validation,tag)[0]
    assert a.names==a.capture_keys
    err=np.max(np.abs(test-a.m),axis=(0,2,3))
    weight=np.max(np.abs(a.captured-a.coefs),axis=0)
    print(who,tag,len(test),'worst transform',round(float(err.max()),7),a.joints[err.argmax()],
          'weight',round(float(weight.max()),7),a.names[weight.argmax()],flush=True)
    for values,names in [(err,a.joints),(weight,a.names)]:
        if values.max()>.0008:print({names[i]:round(float(values[i]),5) for i in np.argsort(-values)[:10]})
    return err.max()<.0008 and (not check_weights or weight.max()<.0008)

if __name__=='__main__':
    assert all([check(who,tag.removesuffix('-valid'),tag.endswith('-valid')) for tag in sys.argv[1:] for who in PAIR])
