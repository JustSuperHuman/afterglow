using System.Runtime.InteropServices;
using Microsoft.UI.Xaml.Controls;
using Afterglow.Rendering;

namespace Afterglow.App;

internal static class SwapChainHost
{
    public static unsafe void Attach(SwapChainPanel panel,RenderSurface surface)
    {
        var pointer=WinRT.MarshalInspectable<SwapChainPanel>.FromManaged(panel);
        try
        {
            var guid=new Guid("63aad0b8-7c24-40ff-85a8-640d944cc325");Marshal.ThrowExceptionForHR(Marshal.QueryInterface(pointer,ref guid,out var native));
            try {var vtable=*(nint**)native;var set=(delegate* unmanaged[Stdcall]<nint,nint,int>)vtable[3];Marshal.ThrowExceptionForHR(set(native,surface.SwapChain.NativePointer));}
            finally{Marshal.Release(native);}
        }
        finally{Marshal.Release(pointer);}
    }
}
