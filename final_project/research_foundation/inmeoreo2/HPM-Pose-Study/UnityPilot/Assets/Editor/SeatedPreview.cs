using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class SeatedPreview
{
    [Serializable] private class Part { public float x, y, z, radius, r, g, b; }
    [Serializable] private class Frame { public Part[] parts; public float scale, cx, cy; }

    // Import one procedural frame, in the same orthographic camera coordinates as its labels.
    [MenuItem("ACCESS DANCE/Render seated sample")]
    public static void Render()
    {
        var root = Path.GetFullPath(Path.Combine(Application.dataPath, "../.."));
        var frame = JsonUtility.FromJson<Frame>(File.ReadAllText(Path.Combine(root, "synthetic/scene/000.json")));
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var shader = Shader.Find("Unlit/Color");
        if (shader == null) throw new InvalidOperationException("Missing unlit material shader");
        foreach (var piece in frame.parts)
        {
            var sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            sphere.transform.position = new Vector3(piece.x, piece.y, piece.z);
            sphere.transform.localScale = Vector3.one * (2f * piece.radius);
            var material = new Material(shader);
            material.color = new Color(piece.r / 255f, piece.g / 255f, piece.b / 255f);
            sphere.GetComponent<Renderer>().sharedMaterial = material;
        }
        var camera = new GameObject("Dataset camera").AddComponent<Camera>();
        camera.transform.position = new Vector3((63.5f-frame.cx)/frame.scale, (frame.cy-63.5f)/frame.scale, 0);
        camera.orthographic = true;
        camera.orthographicSize = 64f/frame.scale;
        camera.aspect = 1f;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(.16f,.21f,.28f);
        var texture = new RenderTexture(128,128,24);
        var pixels = new Texture2D(128,128,TextureFormat.RGB24,false);
        camera.targetTexture = texture;
        var old = RenderTexture.active;
        try
        {
            camera.Render();
            RenderTexture.active = texture;
            pixels.ReadPixels(new Rect(0,0,128,128),0,0);
            pixels.Apply();
            File.WriteAllBytes(Path.Combine(root,"synthetic/unity_sample.png"), pixels.EncodeToPNG());
        }
        finally
        {
            RenderTexture.active = old;
            camera.targetTexture = null;
            UnityEngine.Object.DestroyImmediate(pixels);
            UnityEngine.Object.DestroyImmediate(texture);
        }
    }
}
