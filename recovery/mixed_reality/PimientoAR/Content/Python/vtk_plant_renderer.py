"""Render the full pimiento mesh from an OpenCV camera pose using VTK."""

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


class PlantRenderer:
    """Small offscreen 3D renderer whose view matches OpenCV camera intrinsics."""

    def __init__(self, mesh_data, width, height, scale=1.0):
        self.width = int(width)
        self.height = int(height)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(1.0, 0.0, 1.0)
        self.renderer.SetBackground2(1.0, 0.0, 1.0)
        self.renderer.GradientBackgroundOff()

        raw = np.asarray(mesh_data["vertices"], dtype=np.float64)
        # Assimp presents the FBX's Y-up coordinates; convert to Z-up and put
        # the plant base at the marker origin, centered on its floor footprint.
        points = raw[:, [0, 2, 1]].copy()
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        points[:, 0] -= 0.5 * (minimum[0] + maximum[0])
        points[:, 1] -= 0.5 * (minimum[1] + maximum[1])
        points[:, 2] -= minimum[2]

        vtk_points = vtk.vtkPoints()
        vtk_points.SetDataTypeToFloat()
        for point in points:
            vtk_points.InsertNextPoint(float(point[0]), float(point[1]), float(point[2]))

        polygons = vtk.vtkCellArray()
        cell_colors = vtk.vtkUnsignedCharArray()
        cell_colors.SetName("PlantMaterialColor")
        cell_colors.SetNumberOfComponents(3)
        colors = self._material_colors(mesh_data["materials"])
        for face in mesh_data["faces"]:
            tri = vtk.vtkTriangle()
            # The Y/Z swap is a reflection, so reverse winding to keep normals.
            for corner, vertex_index in enumerate((face[0], face[2], face[1])):
                tri.GetPointIds().SetId(corner, int(vertex_index))
            polygons.InsertNextCell(tri)
            material_index = min(max(int(face[3]), 0), len(colors) - 1)
            cell_colors.InsertNextTuple3(*colors[material_index])

        poly = vtk.vtkPolyData()
        poly.SetPoints(vtk_points)
        poly.SetPolys(polygons)
        poly.GetCellData().SetScalars(cell_colors)
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(poly)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        normals.Update()

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.SetScale(float(scale), float(scale), float(scale))
        actor.GetProperty().SetLighting(True)
        actor.GetProperty().SetAmbient(0.45)
        actor.GetProperty().SetDiffuse(0.65)
        actor.GetProperty().SetSpecular(0.08)
        actor.GetProperty().SetSpecularPower(20.0)
        actor.GetProperty().BackfaceCullingOff()
        self.renderer.AddActor(actor)

        light = vtk.vtkLight()
        light.SetLightTypeToSceneLight()
        light.SetPosition(-2.0, -3.0, 4.0)
        light.SetFocalPoint(0.0, 0.0, 0.8)
        light.SetIntensity(1.0)
        self.renderer.AddLight(light)

        self.camera = vtk.vtkCamera()
        self.camera.SetClippingRange(0.01, 100.0)
        self.camera.UseExplicitProjectionTransformMatrixOn()
        self.renderer.SetActiveCamera(self.camera)

        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetShowWindow(False)
        self.window.SetMultiSamples(0)
        self.window.SetAlphaBitPlanes(0)
        self.window.SetSize(self.width, self.height)
        self.window.AddRenderer(self.renderer)

        self.capture = vtk.vtkWindowToImageFilter()
        self.capture.SetInput(self.window)
        self.capture.SetInputBufferTypeToRGB()
        self.capture.ReadFrontBufferOff()

    @staticmethod
    def _material_colors(materials):
        output = []
        for material in materials:
            name = material["name"].lower()
            if "stem" in name:
                color = (40, 74, 14)
            elif "yellow" in name:
                color = (239, 185, 42)
            elif "red" in name:
                color = (185, 38, 22)
            elif "pepper" in name and "green" in name:
                color = (39, 130, 18)
            elif "leaf" in name:
                color = (43, 119, 19)
            else:
                diffuse = material.get("diffuse", [0.3, 0.3, 0.3])
                color = tuple(int(np.clip(channel * 255, 0, 255)) for channel in diffuse[:3])
            output.append(color)
        if not output:
            return [(43, 119, 19)]
        return output

    def render(self, rvec, tvec, camera_matrix):
        rotation, _ = __import__("cv2").Rodrigues(rvec)
        camera_to_marker = rotation.T
        position = (-camera_to_marker @ np.asarray(tvec).reshape(3)).astype(float)
        forward = (camera_to_marker @ np.array([0.0, 0.0, 1.0])).astype(float)
        up = (camera_to_marker @ np.array([0.0, -1.0, 0.0])).astype(float)
        self.camera.SetPosition(*position.tolist())
        self.camera.SetFocalPoint(*(position + forward).tolist())
        self.camera.SetViewUp(*up.tolist())

        fx = float(camera_matrix[0, 0])
        fy = float(camera_matrix[1, 1])
        cx = float(camera_matrix[0, 2])
        cy = float(camera_matrix[1, 2])
        projection = vtk.vtkMatrix4x4()
        values = [
            [2.0 * fx / self.width, 0.0, 1.0 - 2.0 * cx / self.width, 0.0],
            [0.0, 2.0 * fy / self.height, 2.0 * cy / self.height - 1.0, 0.0],
            [0.0, 0.0, -1.0002, -0.020002],
            [0.0, 0.0, -1.0, 0.0],
        ]
        for row in range(4):
            for column in range(4):
                projection.SetElement(row, column, values[row][column])
        self.camera.SetExplicitProjectionTransformMatrix(projection)

        self.window.Render()
        self.capture.Modified()
        self.capture.Update()
        image = vtk_to_numpy(self.capture.GetOutput().GetPointData().GetScalars())
        image = image.reshape((self.height, self.width, 3))
        return np.flipud(image).copy()

    def close(self):
        self.window.Finalize()
